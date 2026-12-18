# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Routed-expert kernels of a gate-only ReLU² MoE with a per-expert output RMSNorm: MXFP8 activations x MXFP4 weights
on the native gfx950 scaled MFMA, H 8192, I 4096, E 32, top 8. Adapted from ``moe/mxfp4_h5120_i2304_e48_top6``:
gate-only GEMM1 with ReLU², an unweighted GEMM2 and a normalizing combine.

Rows arrive sorted by expert in blocks of ``bm`` rows (``compile_sort``); a block never mixes experts, a padding row
names token ``n_tokens`` and loads zeros. ``compile_gemm1``: a workgroup owns ``bm`` rows x ``tn`` intermediate
columns, one wave owns ``16 * ni`` columns with their whole quant groups (gate-only weights in the non-gated layout,
two 16-column tiles per scale word); the ``kw`` K-waves sum their FP32 partials through LDS in rank order, then ReLU²
in FP32 and the MXFP8 quant are written as e4m3 codes and e8m0 scales of the sorted row (16-row blocks, per K step one
word of four scales per row). ``compile_gemm2``: a workgroup owns ``bm`` rows x ``tn`` columns over the whole K and
writes ``bf16(y)`` to the (token, slot) row through a bf16 LDS tile, so every output element has one writer.
``compile_combine`` normalizes each of a token's 8 slots with its expert's scale (``bf16(y * rstd * scale)``, rstd
over the slot's whole row) and sums them, route-weighted, in slot order.

The K loops: the weights go straight into VGPRs (one 1 KB fragment per wave and 16 columns), the activation rows
through an LDS ring by async DMA, the activation scales through LDS (one DMA per tile), the next step's loads are
issued between the MFMAs of this one, and the next row tile's fragment is read under the MFMAs of this one. ``nwv`` 8
runs two waves per SIMD. The local expert count ``ne`` (default 32) only sizes counters and tables; the sort caps it at
``NE_MAX``, the tensor-parallel GEMM1 and GEMM2 (on AITER's sort) do not.

w2 in the row layout (``w2r``, ``host.w2_shuffled_to_rows_``): per expert and ``W2R_SLICE``-column slice, one
``W2R_SLICE / 2``-byte row per intermediate index, the 8-byte halves of each 16-byte chunk swapped on rows with bit
``W2R_SWAP_BIT`` set. GEMM2's weights then reach LDS by async DMA through a ring and the MFMAs through transposing reads
(``ds_read_b64_tr_b4``), which give the shuffled layout's operands in its K order, so the outputs are the same bits;
the swap keeps those reads free of bank conflicts. In the fused launch up to 256 tokens, GEMM2 also skips w2's rows
that ReLU² zeroes: a GEMM1 tile writes its block's live mask (a bit per intermediate column with a nonzero code in some
row of the block) write-through before its ready count, and a GEMM2 tile turns the weight DMA of each dead K row into
an out-of-range load with the same instructions. That LDS slot keeps stale finite codes, which multiply exact zeros.

``compile_experts`` runs the three in one launch: workgroups [0, N1) are GEMM1 tiles, then GEMM2 tiles, then
``COMBINE_WGS`` combine workgroups of ``cw`` tokens, so a GEMM2 tile starts on the CUs GEMM1 leaves while its last
tiles run. A GEMM1 workgroup stores its rows write-through and counts itself in its block's ready counter; a GEMM2
tile waits for its block's counter before it loads the rows, the weights are in flight meanwhile; a combine workgroup
waits for every GEMM2 tile. Up to ``COMBINE_SPLIT_TOKENS`` tokens, a GEMM2 tile also stores each of its
rows' sum of squares over its columns (write-through, after the slot rows), and ``COMBINE_SPLIT`` combine workgroups
per token each normalize a share of the columns with the rstd those sums give, so no workgroup streams a whole
token's slots twice. The counters (``READY``) only order work, every output element has one writer, and the
last consumer of a counter resets it for the next call. Deadlock-free: a workgroup only waits for workgroups of lower
ids, and each XCD dispatches its workgroups in id order. An expert with several blocks loads its weights cached
(``hot``), so that blocks running at the same time share them in L2; a lone block streams them non-temporally.
"""
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.compiler.mlir_utils import convert_to_mlir_attr
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from amd_kernels.common import buffer_ops
from amd_kernels.warm_up import launcher

H, I, E, TOPK = 8192, 4096, 32, 8  # E: the tuned default of the local expert count (EPLB: up to NE_MAX)
NE_MAX = 64  # the sort's wave scan holds 64 experts (one per lane); routes elsewhere count in slot NE_MAX
KT1, KT2 = H // 128, I // 128  # 128-K MFMA steps of GEMM1 / GEMM2
THREADS = 256
SC1 = 16  # cache policy bit: device-scope (write-through) stores
READY_STRIDE = 256  # bytes between two blocks' counters (ready count, then consumer count)
COMBINE_WGS = 256  # combine workgroups of the fused launch: one per CU, each with ``cw`` tokens (cw * 256 >= tokens)
COMBINE_SPLIT = 4  # combine workgroups per token up to COMBINE_SPLIT_TOKENS tokens
COMBINE_SPLIT_TOKENS = 40
SSQ_COLS = 128  # columns per square sum of a slot row (``row_ssq``), whatever GEMM2's tile width
W2R_SLICE, W2R_SWAP_BIT = 1024, 5  # w2's row layout (module docstring)
assert COMBINE_SPLIT_TOKENS * COMBINE_SPLIT <= COMBINE_WGS


# Tensor-parallel fused launch (``compile_tp_fused``): byte offsets in a rank's pool (hipMalloc, mapped on every peer)
# and in its control words (uncached, mapped on every peer). Sized for TP_MAX_TOKENS tokens of 256 experts, bm 16.
TP_MAX_TOKENS = 64
TP_E = 256
TP_BM = 16
TP_ROWS = (TP_MAX_TOKENS * TOPK // TP_BM + min(TP_E, TP_MAX_TOKENS * TOPK)) * TP_BM
TP_Q = 0  # MXFP8 intermediate codes of the sorted rows, GEMM2's operand layout
TP_S = TP_Q + TP_ROWS * I  # their e8m0
TP_SSQ = TP_S + TP_ROWS * (I // 32)  # fp32 square sums [tokens, 8, H / 128], rank-major partials
TP_SHSSQ = TP_SSQ + TP_MAX_TOKENS * TOPK * (H // 128) * 4  # the shared expert's [tokens, 8 ranks]
TP_LAND = TP_SHSSQ + TP_MAX_TOKENS * 8 * 4  # bf16 output rows [tokens, H]: every rank's columns
TP_POOL = (TP_LAND + TP_MAX_TOKENS * H * 2 + 65535) // 65536 * 65536
# Control words, one i32 per (item, source rank), written only by that source with the call's epoch + 1 (no counts,
# no resets: a word older than the call's epoch is ignored, so an aborted call leaves nothing behind):
TP_BLOCKS = TP_ROWS // TP_BM
TP_READY = 0  # [block][source]: the source's GEMM1 tiles of the block stored their columns
TP_DONE = TP_READY + TP_BLOCKS * 32  # [source]: every GEMM2 block of the source stored its square sums
TP_HASH = TP_DONE + 64  # [source]: the source's routing hash of the call (sort launch)
TP_ERRW = TP_HASH + 64  # [source]: the epoch + 1 of the call at whose end the source raised its sticky error
TP_LANDW = TP_ERRW + 64  # [token][source part]: the source's columns of the token landed
TP_CTL = (TP_LANDW + TP_MAX_TOKENS * 32 + 4095) // 4096 * 4096
# This rank's own state (``LOC``, i32 device words): the call epoch (bumped by the call's last combine workgroup), the
# sticky error (a wait passed its deadline or the ranks' routing hashes differ: later waits are skipped), whether a
# rank of the group raised its error (``TP_ERRW``) in an earlier call (read at the end of a call: every rank sets it at
# the same call), and local last-arriver counts that always complete within a call (their arrivals never wait)
LOC_EP, LOC_ERR, LOC_RET, LOC_BRET, LOC_PEER = 0, 16, 32, 48, 64
LOC_G1C = 80  # [block] GEMM1 tiles done, 16 words apart
LOC_G2C = LOC_G1C + 16 * TP_BLOCKS  # [block] GEMM2 tiles done
LOC_WORDS = LOC_G2C + 16 * TP_BLOCKS
TP_DEADLINE = 200_000_000  # s_memrealtime ticks (100 MHz): 2 s
TP_ERRCHECK = 20_000  # a wait this long (200 us) also stops on a raised error
SYS = 0x11  # sc0 | sc1: system-scope write-through stores, system-coherent loads


def max_blocks(n_tokens: int, block_m: int, ne: int = E) -> int:
    """Bound on the row blocks of ``n_tokens`` tokens: every active expert pads by < ``block_m`` rows."""
    pairs = n_tokens * TOPK
    return pairs // block_m + min(ne, pairs)


def _raw(x):
    return x.ir_value() if hasattr(x, "ir_value") else x


_ALU_CROSSES = 0x406  # sched_barrier mask: VALU, SALU, transcendental may cross (VMEM, LDS, MFMA keep source order)


def _mfma(a, b, acc, sa, sb, byte, *, w_first):
    """Scaled 16x16x128 MFMA, FP4 weights x FP8 activations. ``w_first``: the weights are operand A
    (output ``[weight column, row]``); ``byte`` picks the weight scale's byte (op_sel)."""
    c = Vec.filled(4, 0.0, fx.Float32) if acc is None else acc
    cbsz, blgp = (4, 0) if w_first else (0, 4)
    op_a, op_b = (byte, 0) if w_first else (0, byte)
    fx.rocdl.sched_barrier(_ALU_CROSSES)
    r = fx.rocdl.mfma_scale_f32_16x16x128_f8f6f4(
        T.vec(4, T.f32),
        [_raw(a), _raw(b), _raw(c), cbsz, blgp, op_a, _raw(sa), op_b, _raw(sb)],
    )
    fx.rocdl.sched_barrier(_ALU_CROSSES)
    return r


def _hold(xs):
    """Scheduling fence between the last MFMA and the epilogue that reads the accumulators."""
    fx.rocdl.sched_barrier(0)
    return list(xs)


def _lds_ptr(base, off):
    return llvm.inttoptr(ir.Type.parse("!llvm.ptr<3>"), _raw(fx.Int64(base + off)))


def _load8(rsrc, off, soff, plane=64):
    """K [16 q, 16 q + 16) and [64 + 16 q, 80 + 16 q) of a 128-K step (lane group q) as one 8-dword MFMA operand: the
    FP8 operand layout of the scaled MFMA, which pairs with the FP4 operand's K [32 q, 32 q + 32). ``plane``: bytes
    between the two 16-byte halves."""
    lo = Vec(buffer_ops.buffer_load(rsrc, off, vec_width=4, dtype=fx.Int32, soffset_bytes=soff))
    hi = Vec(buffer_ops.buffer_load(rsrc, off + plane // 4, vec_width=4, dtype=fx.Int32, soffset_bytes=soff))
    return Vec.from_elements([lo[j] for j in range(4)] + [hi[j] for j in range(4)], fx.Int32)


def _load_u8(rsrc, off, soff):
    """One activation-scale byte for this lane, zero-extended by the load itself: no VALU between the load and its
    MFMA, so the compiler cannot place a wait for it right behind the load."""
    from flydsl._mlir.dialects import arith

    v = buffer_ops.buffer_load(rsrc, off, vec_width=1, dtype=ir.IntegerType.get_signless(8), soffset_bytes=soff)
    return fx.Int32(arith.extui(T.i32, _raw(v)))


def _dma(rsrc, lds_addr, voff, soff, aux=0):
    """Async ``buffer_load ... lds``: 16 bytes per lane into LDS at the wave-uniform ``lds_addr`` + 16 * lane; the
    caller closes the stage with ``asyncmark`` and waits with ``wait_asyncmark``. ``aux``: cache policy bits."""
    lds = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), _raw(fx.Int32(fx.rocdl.readfirstlane(T.i32, lds_addr))))
    fx.rocdl.raw_ptr_buffer_load_async_lds(rsrc, lds.result, fx.Int32(16).ir_value(), fx.Int32(voff).ir_value(),
                                           fx.Int32(soff).ir_value(), fx.Int32(0).ir_value(),
                                           aux=convert_to_mlir_attr(aux))


def _lds_tr4(addr):
    """``ds_read_b64_tr_b4``: in each 16-lane group, lane ``p`` names a row of 16 nibbles; lane ``l`` gets nibble ``l``
    of the group's 16 rows (row ``p`` in nibble ``p``)."""
    from flydsl._mlir.dialects import rocdl

    return Vec(rocdl.ds_read_tr4_b64_(T.vec(2, T.i32), _lds_ptr(addr, 0)))


def _lds_load8(base, lo_off, hi_off):
    """Two 16-byte LDS reads as one 8-dword MFMA operand."""
    lo = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(base, lo_off), alignment=16))
    hi = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(base, hi_off), alignment=16))
    return Vec.from_elements([lo[j] for j in range(4)] + [hi[j] for j in range(4)], fx.Int32)


def _relu2(g):
    r = (g > fx.Float32(0)).select(g, fx.Float32(0))
    return r * r


def _e8m0(amax):
    """e8m0 exponent of ceil_pow2(amax / 448), floored at 1; 255 (NaN / Inf) is not bumped."""
    u = (amax * fx.Float32(1.0 / 448.0)).bitcast(fx.Int32)
    e = (u >> 23) & 255
    bump = ((u & 0x7FFFFF) != 0) & (e < 255)
    e = bump.select(e + 1, e)
    return (e < 1).select(fx.Int32(1), e)


def _fp8(old, a, b, scale, hi):
    """v_cvt_scalef32_pk_fp8_f32: (a, b) / scale -> 2 e4m3 into the low (``hi`` False) or high half of ``old``."""
    ty = ir.VectorType.get([2], ir.IntegerType.get_signless(16))
    old_v = llvm.bitcast(ty, fx.as_ir_value(old))
    res = llvm.call_intrinsic(ty, "llvm.amdgcn.cvt.scalef32.pk.fp8.f32",
        [old_v, fx.as_ir_value(a), fx.as_ir_value(b), fx.as_ir_value(scale), fx.Boolean(hi).ir_value()], [], [])
    return fx.Int32(llvm.bitcast(T.i32, res))


def _lds_atomic_add_i32(ptr, value):
    """``old = *ptr; *ptr += value`` on an LDS i32 pointer (workgroup scope)."""
    return fx.Int32(llvm.AtomicRMWOp(
        llvm.AtomicBinOp.add, ptr.llvm_ptr, fx.Int32(value).ir_value(), llvm.AtomicOrdering.monotonic,
        syncscope="workgroup", alignment=4).result)


def _lds_atomic_or_i32(ptr, value):
    """``*ptr |= value`` on an LDS i32 pointer (workgroup scope)."""
    llvm.AtomicRMWOp(llvm.AtomicBinOp._or, ptr.llvm_ptr, fx.Int32(value).ir_value(), llvm.AtomicOrdering.monotonic,
                     syncscope="workgroup", alignment=4)


def _wave_sum_i32(x):
    """The sum of an i32 over the 64 lanes of a wave, minus the lane's own value (so ``x + _wave_sum_i32(x)`` is the
    wave total in every lane)."""
    t = x
    for sh in range_constexpr(6):
        t = t + t.shuffle_xor(1 << sh, 64)
    return t - x


def _popc(x):
    return fx.Int32(llvm.call_intrinsic(T.i32, "llvm.ctpop.i32", [_raw(fx.Int32(x))], [], []))


_SCAN_DPP = ((0x111, 0xF, True), (0x112, 0xF, True), (0x114, 0xF, True), (0x118, 0xF, True),
             (0x142, 0xA, False), (0x143, 0xC, False))


def _wave_incl_scan(x):
    """Inclusive prefix sum of an i32 over the 64 lanes of a wave (DPP, no LDS)."""
    from flydsl._mlir.dialects import rocdl

    zero = _raw(fx.Int32(0))
    for ctrl, row_mask, bound in _SCAN_DPP:
        x = x + fx.Int32(rocdl.update_dpp(T.i32, zero, _raw(x), ctrl, row_mask, 0xF, bound))
    return x


def _tensor_addr(t):
    return fx.Int64(fx.ptrtoint(fx.get_iter(t)))


def _atomic_agent(op, addr, value):
    ptr_ty = fx.PointerType.get(T.i32, address_space=fx.AddressSpace.Global, alignment=4)
    ptr = fx.inttoptr(ptr_ty, fx.Int64(addr))
    return fx.Int32(llvm.AtomicRMWOp(op, ptr.llvm_ptr, fx.Int32(value).ir_value(), llvm.AtomicOrdering.monotonic,
                                     syncscope="agent", alignment=4).result)


def _poll(addr):
    """Thread 0's first read of the counter at ``addr`` (device scope; the other lanes' out-of-range offset drops
    theirs), issued before the tile's loads so its latency overlaps them: ``_await`` consumes it."""
    rsrc = buffer_ops.create_buffer_resource_from_addr(addr, num_records_bytes=8)
    off = (fx.thread_idx.x == 0).select(fx.Int32(0), fx.Int32(0x7FFFFFF0))
    return fx.Int32(llvm.call_intrinsic(T.i32, "llvm.amdgcn.raw.ptr.buffer.atomic.add.i32",
                                        [_raw(fx.Int32(0)), _raw(rsrc), _raw(off), _raw(fx.Int32(0)),
                                         _raw(fx.Int32(SC1))], [], []))


@flyc.jit
def _await(addr, need, got, nap=2):
    """Thread 0 spins from the first read ``got`` until the counter reaches ``need`` (every producer stored its rows
    write-through, then counted); the workgroup waits at a barrier. No acquire fence: no load of this launch touched
    the producers' lines before the wait."""
    if fx.thread_idx.x == 0:
        while got < need:
            fx.rocdl.s_sleep(nap)
            got = _atomic_agent(llvm.AtomicBinOp.add, addr, 0)
    fx.gpu.barrier()


@flyc.jit
def _retire(addr, consumers):
    """A consumer's last act: counts itself at ``addr + 4``; the last of ``consumers`` resets both words to 0 for the
    next call (every consumer has passed its wait, and no producer is left)."""
    if fx.thread_idx.x == 0:
        old = _atomic_agent(llvm.AtomicBinOp.add, addr + fx.Int64(4), 1)
        if old == consumers - 1:
            _atomic_agent(llvm.AtomicBinOp.xchg, addr, 0)
            _atomic_agent(llvm.AtomicBinOp.xchg, addr + fx.Int64(4), 0)


@flyc.jit
def _retire_block(addr, consumers, done):
    """A GEMM2 tile's last act: counts itself at ``addr + 4``; the last of the block's ``consumers`` resets both words
    and counts the block at ``done``."""
    if fx.thread_idx.x == 0:
        old = _atomic_agent(llvm.AtomicBinOp.add, addr + fx.Int64(4), 1)
        if old == consumers - 1:
            _atomic_agent(llvm.AtomicBinOp.xchg, addr, 0)
            _atomic_agent(llvm.AtomicBinOp.xchg, addr + fx.Int64(4), 0)
            _atomic_agent(llvm.AtomicBinOp.add, done, 1)


@flyc.jit
def _signal(addr):
    """Count this workgroup at the counter ``addr``: its stores retire first."""
    fx.rocdl.s_waitcnt(vmcnt=0)
    fx.gpu.barrier()
    if fx.thread_idx.x == 0:
        _atomic_agent(llvm.AtomicBinOp.add, addr, 1)


def _sel(vals, idx):
    """``vals[idx]`` of a list of i64 values (the ranks' addresses) by a select chain."""
    r = vals[0]
    for i in range_constexpr(1, len(vals)):
        r = (idx == i).select(vals[i], r)
    return r


def _gptr(addr):
    ptr_ty = fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 4)
    return fx.inttoptr(ptr_ty, fx.Int64(addr))


def _store_sys(addr, value):
    """System-scope store of an i32 word."""
    fx.generic_store(_gptr(addr), fx.Int32(value), memory_order=fx.AtomicOrdering.Monotonic,
                     syncscope=fx.rocdl.SyncScope.OneAs)


def _load_sys(addr):
    """Volatile system-visible i32 load (a counter other ranks update)."""
    return fx.Int32(fx.generic_load(_gptr(addr), volatile=True, memory_order=fx.AtomicOrdering.Monotonic,
                                    syncscope=fx.rocdl.SyncScope.OneAs))


def _rtc():
    return fx.Int64(llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], []))


def _raised(err, errw, peers):
    """This rank's sticky error word ``err`` OR the ``peers`` raised words at ``errw`` (``TP_ERRW``)."""
    r = _load_sys(err)
    for j in range_constexpr(peers):
        r = r | _load_sys(errw + fx.Int64(4 * j))
    return r


@flyc.jit
def _await_words(addr, n, target, err, bail, errw, peers):
    """Thread 0 waits until each of the ``n`` i32 words at ``addr`` (4 bytes apart, other ranks' epoch words) reached
    ``target`` (wrap-safe), at most ``TP_DEADLINE`` in all; a wait past ``TP_ERRCHECK`` also stops once an error is
    raised (``_raised``: another workgroup's wait timed out, or a rank raised its error). A wait that stops short sets
    the error word ``err`` (the call's rows are then wrong; the host reads the word); with the error set before the
    launch (``bail``) nothing waits. The workgroup waits at a barrier."""
    if fx.thread_idx.x == 0:
        if bail == 0:
            t0 = _rtc()
            short = fx.Int32(0)
            for j in range_constexpr(n):
                got = _load_sys(addr + fx.Int64(4 * j))
                stop = fx.Int32(0)
                while (got - target < 0) & (stop == 0):
                    fx.rocdl.s_sleep(1)
                    dt = _rtc() - t0
                    stop = (dt > fx.Int64(TP_DEADLINE)).select(fx.Int32(1), fx.Int32(0))
                    if dt > fx.Int64(TP_ERRCHECK):  # no extra loads in a short wait
                        stop = stop | (_raised(err, errw, peers) != 0).select(fx.Int32(1), fx.Int32(0))
                    got = _load_sys(addr + fx.Int64(4 * j))
                short = short | stop
            if short != 0:
                _atomic_agent(llvm.AtomicBinOp.add, err, 1)
    fx.gpu.barrier()


@flyc.jit
def _signal_words(ctls, rot, off, value):
    """Thread 0 stores ``value`` at ``off`` in every rank's control words, the peer order rotated by ``rot``."""
    if fx.thread_idx.x == 0:
        for j in range_constexpr(len(ctls)):
            _store_sys(_sel(ctls, (rot + j) % len(ctls)) + off, value)


@flyc.jit
def _last_arriver(addr, n):
    """Thread 0: counts this workgroup at the local word ``addr``; the ``n``-th arrival resets it and gets 1 (else 0).
    Arrivals never wait, so the count always completes within the call."""
    last = fx.Int32(0)
    if fx.thread_idx.x == 0:
        old = _atomic_agent(llvm.AtomicBinOp.add, addr, 1)
        if old == n - 1:
            _atomic_agent(llvm.AtomicBinOp.xchg, addr, 0)
            last = fx.Int32(1)
    return last


@functools.cache
def _gemm1_tile(*, kw, pf, bm, ni, nbuf, signal=False, nwv=4, ne=E, hot=False, ks=1, afull=False, icols=I,
                route_out=False, peers=0, mask_out=False):
    """The GEMM1 tile body ``tile(base, rb, A, AS, W, WS, Q, S, IDS, EIDS, NV, m, rows, nmb, ready)`` of workgroup
    ``rb`` (``base`` its LDS), and its columns per workgroup and LDS bytes. ``nbuf`` > 0: the activation rows of the
    block stream through an ``nbuf``-stage LDS ring by async DMA (gathered by token, written in MFMA fragment order)
    and every wave reads them from there (``kw`` 1). ``signal``: write-through stores, counted at ``ready``. ``nwv``
    waves per workgroup (8: two waves per SIMD, ``bm`` >= 64). ``hot``: an expert with several blocks loads its weights
    cached, so that the blocks running at the same time share them in L2. ``ks``: 128-K steps per ring stage (one
    barrier per stage). ``afull``: a DMA slot holds 8 whole 128-byte row segments (one cache line each) with the
    16-byte chunks of row ``r`` (in its 16-row tile) rotated by ``chunk ^ (r >> 1)``, so the fragment reads stay free of
    bank conflicts; otherwise a slot holds 16 rows x 64 bytes (two slots per line). ``icols``: the intermediate columns
    of each expert's W1 (``I``; a tensor-parallel rank's slice holds ``I / tp``). ``route_out``: write route
    ``token * TOPK + slot``'s row (``[rows, icols]`` codes, ``[rows, icols / 32]`` e8m0, row-major) instead of the sorted
    row in GEMM2's operand layout. ``peers`` (a tensor-parallel group of ``peers`` ranks, ``icols = I / peers``): the
    rank's columns ``me * icols ..`` of the sorted rows in GEMM2's operand layout go to every rank's intermediate
    (``peer``: ``(me, pools, ctls)``, the rows at ``pools[r] + TP_Q`` / ``TP_S``) by system-scope write-through stores,
    then the block's last tile on the rank stores the call's epoch into the block's word of the rank on every rank
    (``ctls[r] + TP_READY``; ``peer`` also carries the local state address, the epoch and the sticky error); ``Q`` /
    ``S`` / ``ready`` are unused."""
    assert ks == 1 or nbuf > 0 and bm >= 32
    assert route_out or icols == I or peers  # GEMM2's operand layout spans the whole intermediate
    assert not peers or (icols * peers == I and signal and not route_out and nbuf == 0)
    assert not afull or nbuf > 0 and bm >= 32
    # mask_out: the block's live mask, one dword per 32 columns after the ``rows`` x 4096 codes of ``Q``
    assert not mask_out or (bm == 16 and signal and icols == I and not (peers or route_out))
    assert kw in (1, 2, 4) and bm in (16, 32, 64, 128) and ni in (2, 4, 8) and (nbuf == 0 or kw == 1 and bm >= 32)
    assert nwv == 4 or bm >= 64 and nbuf > 0 and kw == 1
    nw = nwv // kw
    tn, kt, mr = nw * 16 * ni, KT1 // kw, bm // 16
    assert kt % 2 == 0 and icols % tn == 0  # one weight-scale word covers two K steps
    sag = 4 if kt % 4 == 0 else 2  # K steps per activation-scale load
    nacc = mr * ni
    apipe = nbuf > 0 and bm >= 32  # the MFMAs of one row tile run under the LDS read of the next
    pitch = bm * 128 * ks  # one ring stage: bm rows x ks 128-K steps
    sc_rounds = -(-(-(-(bm * (H // 32)) // 1024)) // nwv)  # DMA rounds of the block's scale tile (bm rows x 256 B)
    lds = max(4 * nacc * 64 * 16 if kw > 1 else 0, nbuf * pitch + (sc_rounds * nwv * 1024 if nbuf else 0), 16)
    st_kw = {"cache_modifier": SYS if peers else SC1} if signal else {}

    @flyc.jit
    def tile(base, rb, A, AS, W, WS, Q, S, IDS, EIDS, NV, m, rows, nmb, ready, peer=None):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        nk, kk = wave % nw, wave // nw
        mb, nb = rb // (icols // tn), rb % (icols // tn)
        nr = fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(fx.Int32(NV[0]))))
        e_raw = fx.Int32(EIDS[mb])  # read beside NV and the neighbours' ids, used below them
        if const_expr(hot):
            e_prev = fx.Int32(EIDS[(mb > 0).select(mb - 1, mb)])
            e_next = fx.Int32(EIDS[(mb + 1 < nmb).select(mb + 1, mb)])
        expert = fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(e_raw)))

        def run(wcm):
                col = nb * tn + nk * 16 * ni
                ar = buffer_ops.create_buffer_resource(A, max_size=False, num_records_bytes=m * H)
                sr = buffer_ops.create_buffer_resource(AS, max_size=False, num_records_bytes=m * (H // 32))
                wr = buffer_ops.create_buffer_resource(W, max_size=False, num_records_bytes=icols * H // 2,
                                                       base_byte_offset=fx.Int64(expert) * (icols * H // 2))
                ws = buffer_ops.create_buffer_resource(WS, max_size=False, num_records_bytes=ne * icols * (H // 32))
                if const_expr(peers):
                    me, pools, ctls = peer[:3]
                    gcol = me * icols  # the rank's first intermediate column
                else:
                    qr = buffer_ops.create_buffer_resource(Q, max_size=False, num_records_bytes=rows * icols)
                    ss = buffer_ops.create_buffer_resource(S, max_size=False, num_records_bytes=rows * (icols // 32))
                if const_expr(mask_out):
                    mskr = buffer_ops.create_buffer_resource_from_addr(_raw(_tensor_addr(Q) + fx.Int64(rows) * I),
                                                                       num_records_bytes=nmb * (I // 32) * 4)
                idv = [fx.Int32(IDS[mb * bm + mi * 16 + l16]) for mi in range_constexpr(mr)]
                tok = [v & 0xFFFFFF for v in idv]
                if const_expr(route_out):
                    route = [(v & 0xFFFFFF) * TOPK + ((v >> 24) & 255) for v in idv]
                ad = [(tok[mi] * H + kk * (kt * 128) + q16 * 16) // 4 for mi in range_constexpr(mr)]
                sd = [tok[mi] * (H // 32) // 4 + kk * kt for mi in range_constexpr(mr)]
                wd = [((col // 16 + j) * KT1 * 1024 + q16 * 256 + l16 * 16) // 4 + kk * kt * 256
                      for j in range_constexpr(ni)]
                swd = [((expert * (icols // 32) + (col // 16 + j) // 2) * (KT1 // 2)) * 64 + q16 * 16 + l16
                       + kk * (kt // 2) * 64 for j in range_constexpr(ni)]
                if const_expr(nbuf):
                    # DMA slot d of a stage: row tile d // 2, K half d % 2; this wave issues d = wave + nwv j
                    dma_src = []
                    for j in range_constexpr(2 * mr // nwv):
                        d = wave + nwv * j
                        if const_expr(afull):
                            r16 = (d % 2) * 8 + lane // 8
                            t_d = fx.Int32(IDS[mb * bm + (d // 2) * 16 + r16]) & 0xFFFFFF
                            dma_src.append(t_d * H + ((lane % 8) ^ (r16 >> 1)) * 16)
                        else:
                            t_d = fx.Int32(IDS[mb * bm + (d // 2) * 16 + l16]) & 0xFFFFFF
                            dma_src.append(t_d * H + (d % 2) * 64 + q16 * 16)

                    # scale tile DMA: lane chunk n = (nwv q + wave) * 64 + lane of 16 B is chunk n // bm (4 K steps) of
                    # row n % bm, so that 16 rows' words of one K step sit in 16 different bank quads (chunks past the
                    # tile read a valid row and land in the padding)
                    sc_src = []
                    for q in range_constexpr(sc_rounds):
                        n = (wave + nwv * q) * 64 + lane
                        r = n % bm
                        c = n // bm
                        c = (c < H // 32 // 16).select(c, fx.Int32(H // 32 // 16 - 1))
                        t_r = fx.Int32(IDS[mb * bm + r]) & 0xFFFFFF
                        sc_src.append(t_r * (H // 32) + c * 16)

                    def issue(t):
                        for h in range_constexpr(ks):
                            for j in range_constexpr(2 * mr // nwv):
                                _dma(ar, base + (t % nbuf) * pitch + h * (bm * 128) + (wave + nwv * j) * 1024,
                                     dma_src[j], (t * ks + h) * 128)
                        if const_expr(t == 0):
                            for q in range_constexpr(sc_rounds):
                                _dma(sr, base + nbuf * pitch + (q * nwv + wave) * 1024, sc_src[q], 0)
                        fx.rocdl.asyncmark()

                sav = [None] * mr  # the activation scales of `sag` K steps: one load per row tile
                sbv = [None]  # the weight scales of 2 K steps: one load per column tile

                def load_vec(k):
                    if const_expr(nbuf):
                        aa = None
                    else:
                        aa = [_load8(ar, ad[mi], k * 128) for mi in range_constexpr(mr)]
                    sa = None
                    if const_expr(not nbuf):
                        sa = [_load_u8(sr, sd[mi] * 4 + q16, k * 4) for mi in range_constexpr(mr)]
                    bb = [buffer_ops.buffer_load(wr, wd[j], vec_width=4, dtype=fx.Int32, soffset_bytes=k * 1024,
                                                 cache_modifier=wcm) for j in range_constexpr(ni)]
                    if const_expr(k % 2 == 0):
                        sbv[0] = [buffer_ops.buffer_load(ws, swd[j], vec_width=1, dtype=fx.Int32,
                                                         soffset_bytes=(k // 2) * 256) for j in range_constexpr(ni)]
                    return aa, sa, bb, sbv[0]

                def lds_sa(k):
                    return [(fx.Int32(llvm.load(T.i32, _lds_ptr(base, nbuf * pitch + ((k // 4) * bm + mi * 16 + l16) * 16
                                                                + (k % 4) * 4), alignment=4)) >> (q16 * 8)) & 255
                            for mi in range_constexpr(mr)]

                def load_pieces(k):
                    """The loads of ``load_vec(k)`` as callables, issued one by one between the MFMAs of a step."""
                    bb = [None] * ni
                    pcs = []
                    for j in range_constexpr(ni):
                        def load_b(j=j):
                            bb[j] = buffer_ops.buffer_load(wr, wd[j], vec_width=4, dtype=fx.Int32,
                                                           soffset_bytes=k * 1024, cache_modifier=wcm)
                        pcs.append(load_b)
                    if const_expr(k % 2 == 0):
                        def load_sb():
                            sbv[0] = [buffer_ops.buffer_load(ws, swd[j], vec_width=1, dtype=fx.Int32,
                                                             soffset_bytes=(k // 2) * 256) for j in range_constexpr(ni)]
                        pcs.append(load_sb)

                    def finish():
                        return None, None, bb, sbv[0]

                    return pcs, finish

                acc = [[None] * ni for _ in range(mr)]
                if const_expr(apipe):

                    if const_expr(afull):
                        lane_row = (l16 // 8) * 1024 + (l16 % 8) * 128
                        lo_off = lane_row + ((q16 ^ (l16 >> 1)) * 16)
                        hi_off = lane_row + (((q16 + 4) ^ (l16 >> 1)) * 16)
                    else:
                        lo_off, hi_off = lane * 16, 1024 + lane * 16

                    def lds_frag(k, mi):
                        st = base + ((k // ks) % nbuf) * pitch + (k % ks) * (bm * 128)
                        return _lds_load8(st, (mi * 2) * 1024 + lo_off, (mi * 2) * 1024 + hi_off)

                    for t in range_constexpr(nbuf - 1):
                        issue(t)
                    ring = [load_vec(k) for k in range_constexpr(pf)]
                    nst = kt // ks
                    fx.rocdl.wait_asyncmark(min(nbuf - 2, nst - 1))
                    fx.gpu.barrier()
                    nxt = lds_frag(0, 0)
                    issue(nbuf - 1)
                    for k in range_constexpr(kt):
                        _, _, bb, sb = ring.pop(0)
                        sa = lds_sa(k)
                        pcs, finish = load_pieces(k + pf) if k + pf < kt else ([], None)
                        gap = max(1, (mr * ni) // max(len(pcs), 1))  # MFMAs between two of the next step's loads
                        n_mfma = 0
                        for mi in range_constexpr(mr):
                            cur = nxt
                            # the next row tile's fragment is read while this one's MFMAs run; the last one reads step
                            # k + 1's first, once its stage is in LDS (every wave is done reading step k - 1's)
                            if const_expr(mi + 1 < mr):
                                nxt = lds_frag(k, mi + 1)
                            elif const_expr(k + 1 < kt and (k + 1) % ks != 0):
                                nxt = lds_frag(k + 1, 0)
                            elif const_expr(k + 1 < kt):
                                u = k // ks
                                fx.rocdl.wait_asyncmark(min(nbuf - 2, nst - 2 - u))
                                fx.rocdl.s_waitcnt(lgkmcnt=0)
                                fx.gpu.barrier()
                                nxt = lds_frag(k + 1, 0)
                                if const_expr(u + nbuf < nst):
                                    issue(u + nbuf)
                            for j in range_constexpr(ni):
                                if len(pcs) > 0 and n_mfma % gap == 0:  # the next step's loads, spread over the MFMAs
                                    pcs.pop(0)()
                                n_mfma += 1
                                acc[mi][j] = _mfma(bb[j], cur, acc[mi][j], sb[j], sa[mi], (k % 2) * 2 + j % 2,
                                                   w_first=True)
                        for _ in range_constexpr(len(pcs)):
                            pcs.pop(0)()
                        if finish is not None:
                            ring.append(finish())
                else:
                    if const_expr(nbuf):
                        for t in range_constexpr(nbuf - 1):
                            issue(t)
                    ring = [load_vec(k) for k in range_constexpr(pf)]
                    for k in range_constexpr(kt):
                        if const_expr(nbuf):
                            fx.rocdl.wait_asyncmark(min(nbuf - 2, kt - 1 - k))
                            fx.gpu.barrier()
                        if const_expr(k + pf < kt):
                            ring.append(load_vec(k + pf))
                        aa, sa, bb, sb = ring.pop(0)
                        if const_expr(nbuf):
                            sa = lds_sa(k)
                            st = base + (k % nbuf) * pitch
                            aa = [_lds_load8(st, (mi * 2) * 1024 + lane * 16, (mi * 2 + 1) * 1024 + lane * 16)
                                  for mi in range_constexpr(mr)]
                            if const_expr(k + nbuf - 1 < kt):
                                issue(k + nbuf - 1)
                        for mi in range_constexpr(mr):
                            for j in range_constexpr(ni):
                                acc[mi][j] = _mfma(bb[j], aa[mi], acc[mi][j], sb[j], sa[mi], (k % 2) * 2 + j % 2,
                                                   w_first=True)
                flat = _hold([acc[mi][j] for mi in range(mr) for j in range(ni)])
                if const_expr(kw > 1):
                    for j in range_constexpr(nacc):
                        llvm.StoreOp(_raw(flat[j]), _lds_ptr(base, ((wave * nacc + j) * 64 + lane) * 16), alignment=16)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    fx.gpu.barrier()
                if kk == 0:
                    vals = [Vec(v) for v in flat]
                    for k in range_constexpr(1, kw):
                        for j in range_constexpr(nacc):
                            other = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(
                                base, (((nk + k * nw) * nacc + j) * 64 + lane) * 16), alignment=16))
                            vals[j] = vals[j] + other
                    if const_expr(peers):
                        # built after the K loop (not live across it); peer order rotated by workgroup, so the
                        # workgroups' first stores spread over the links
                        order = [_sel(pools, (rb + j) % peers) for j in range(peers)]
                        qrs = [buffer_ops.create_buffer_resource_from_addr(_raw(a + TP_Q), num_records_bytes=rows * I)
                               for a in order]
                        sss = [buffer_ops.create_buffer_resource_from_addr(_raw(a + TP_S),
                                                                           num_records_bytes=rows * (I // 32))
                               for a in order]
                    for mi in range_constexpr(mr):
                        rblk = mb * mr + mi
                        for g in range_constexpr(ni // 2):
                            y = [[_relu2(fx.Float32(vals[mi * ni + 2 * g + t][v])) for v in range_constexpr(4)]
                                 for t in range_constexpr(2)]
                            amax = fx.math.absf(y[0][0])
                            for t in range_constexpr(2):
                                for v in range_constexpr(4):
                                    z = fx.math.absf(y[t][v])
                                    amax = (amax > z).select(amax, z)
                            for sh in range_constexpr(2):
                                z = amax.shuffle_xor(16 << sh, 64)
                                amax = (amax > z).select(amax, z)
                            e = _e8m0(amax)
                            scale = (e << 23).bitcast(fx.Float32)
                            nz = fx.Int32(0)
                            for t in range_constexpr(2):
                                pk = _fp8(fx.Int32(0), y[t][0], y[t][1], scale, False)
                                pk = _fp8(pk, y[t][2], y[t][3], scale, True)
                                if const_expr(mask_out):
                                    # column 16 t + 4 q16 + b of the 32-column group: code byte b of this lane's row
                                    for b in range_constexpr(4):
                                        live = ((pk >> (8 * b)) & 0x7F) != fx.Int32(0)
                                        nz = nz | (live.select(fx.Int32(1), fx.Int32(0)) << (q16 * 4 + (16 * t + b)))
                                c16 = col // 16 + 2 * g + t  # 16-column tile
                                if const_expr(peers):
                                    c16 = gcol // 16 + c16
                                if const_expr(route_out):
                                    off = route[mi] * icols + c16 * 16 + q16 * 4
                                else:
                                    off = (rblk * (KT2 * 2048) + (c16 // 8) * 2048 + ((c16 % 8) // 4) * 1024
                                           + ((c16 % 4) * 16 + l16) * 16 + q16 * 4)
                                if const_expr(peers):
                                    for qp in qrs:
                                        buffer_ops.buffer_store(pk, qp, off // 4, mask=tok[mi] < m, **st_kw)
                                else:
                                    buffer_ops.buffer_store(pk, qr, off // 4, mask=tok[mi] < m, **st_kw)
                            sg = col // 32 + g
                            if const_expr(peers):
                                sg = gcol // 32 + sg
                            if const_expr(route_out):
                                s_off = route[mi] * (icols // 32) + sg
                            else:
                                s_off = rblk * (KT2 * 64) + (sg // 4) * 64 + l16 * 4 + sg % 4
                            for sp in (sss if peers else [ss]):
                                buffer_ops.buffer_store(e.to(fx.Int8), sp, s_off, offset_is_bytes=True,
                                                        mask=(tok[mi] < m) & (q16 == 0), **st_kw)
                            if const_expr(mask_out):
                                for sh in range_constexpr(6):  # OR over the block's 16 rows and the 4 lane groups
                                    nz = nz | nz.shuffle_xor(1 << sh, 64)
                                buffer_ops.buffer_store(nz, mskr, rblk * (I // 32) + sg, mask=lane == 0, **st_kw)
                if const_expr(peers):
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    fx.gpu.barrier()
                    # the block's last GEMM1 tile on this rank (every tile's stores retired before it counted)
                    # stores the epoch into word [block][me] of every rank
                    loc, ep = peer[3], peer[4]
                    last = _last_arriver(loc + fx.Int64(4 * LOC_G1C) + fx.Int64(mb) * 64, icols // tn)
                    if last == 1:
                        for j in range_constexpr(peers):
                            _store_sys(_sel(ctls, (rb + j) % peers) + (TP_READY + fx.Int64(mb) * 32)
                                       + fx.Int64(me) * 4, ep + 1)
                elif const_expr(signal):
                    _signal(ready + fx.Int64(mb) * READY_STRIDE)

        if mb * bm < nr:
            if const_expr(hot):
                has_prev = (mb > 0) & (e_prev == e_raw)
                has_next = ((mb + 1) * bm < nr) & (e_next == e_raw)
                if has_prev | has_next:
                    run(0)
                else:
                    run(2)
            else:
                run(2)

    return tile, tn, lds


@functools.cache
def _gemm2_tile(*, tn, bm, pf, nbuf, signal=0, rows_out=False, combine=True, hot=False, nwv=4, ne=E, sorted_out=False,
                row_ssq=False, ocols=H, gather=0, peers=0, w2r=0, nbw=3, skip=False):
    """The GEMM2 tile body ``tile(base, rb, A, AS, W, WS, OUT, IDS, WT, EIDS, NV, m, rows, nmb, ready, done)`` of
    workgroup ``rb`` and its LDS bytes. ``nbuf`` > 0: the intermediate rows stream through an ``nbuf``-stage LDS ring
    by async DMA. ``signal`` = GEMM1's tiles per block (> 0): the tile waits for them at ``ready`` after its weight
    loads are in flight, stores write-through and, with ``combine``, counts its block at ``done``. ``rows_out``: the
    row's output goes to row ``token`` (its input row) instead of slot ``token * 8 + slot``. ``nwv`` waves per
    workgroup (8: two waves per SIMD, ``bm`` >= 64, ``tn`` 256). ``sorted_out``: the output row is the sorted row
    (``OUT`` ``[rows, 8192]``, addressed per block from a 64-bit base), and ``done`` is the address of the fp32 square
    sums ``[rows, 8192 / tn]`` of each row's bf16 values over this tile's columns. ``row_ssq``: the same square sums
    per slot row (one per ``SSQ_COLS`` columns), written through after the ``m * 8`` slot rows of ``OUT``. ``ocols``:
    the output columns of each expert's W2 (``H``; a tensor-parallel rank's slice holds ``H / tp``). ``gather`` > 0:
    the intermediate is not GEMM1's sorted operand tiles but route-major MXFP8 rows, row ``token * 8 + slot`` gathered
    for each sorted row, in K blocks of ``gather`` columns: block ``b`` of route ``r`` at byte ``(b * rows + r) *
    gather`` of ``A`` and ``(b * rows + r) * gather / 32`` of ``AS`` (``gather`` ``I``: ``[routes, I]`` row-major;
    ``I / tp``: the ``[tp, rows, I / tp]`` slots of an all-gather); the rows stream through the LDS ring as whole
    128-byte lines (16-byte chunks rotated as GEMM1's ``afull``), the scales as GEMM1's scale tile.

    ``w2r`` 1: w2's codes in the row layout (module docstring), the scales shuffled as for ``w2r`` 0. Each 128-K step's
    ``128 x tn / 2`` bytes go through an ``nbw``-stage LDS ring (the same DMA count on every path); the 16-byte chunks
    of a K row are rotated per row pair."""
    assert tn in (128, 256, 512) and bm in (16, 32, 64, 128) and ocols % tn == 0 and (nbuf == 0 or bm >= 32)
    # the row layout, the row skip and the per-SSQ_COLS square sums are the expert-parallel split's (whole H)
    assert not (w2r or skip or (row_ssq and not peers)) or (ocols == H and not peers and gather == 0)
    assert not peers or tn == SSQ_COLS  # one square sum per tile: the TP combine's partials
    assert nwv == 4 and tn <= 256 or bm >= 64 and nbuf > 0 and tn >= 256
    assert gather == 0 or nbuf > 0 and I % gather == 0 and gather % 512 == 0  # a 16-byte scale chunk in one block
    # ``peers``: a tensor-parallel group's GEMM2 (``ocols = H / peers``) on the rank's own intermediate rows that every
    # rank's GEMM1 wrote (``pools[me] + TP_Q`` / ``TP_S``) once every rank's word of the block is the epoch's; each
    # slot row's square
    # sum over the tile goes to every rank's partials ``pools[r] + TP_SSQ`` ``[m, 8, H / tn]`` at partial
    # ``me * ocols / tn + nb``; the rank's last block stores the epoch into every rank's ``TP_DONE`` word of the rank.
    # ``A`` / ``AS`` / ``ready`` / ``done`` are unused.
    assert not peers or (ocols * peers == H and signal and combine and row_ssq and not (rows_out or sorted_out)
                         and gather == 0 and nbuf == 0)
    ni, mr = tn // (16 * nwv), bm // 16
    tpr = tn // 8  # threads of an output row, 16 bytes each
    rpp = 64 * nwv // tpr  # rows per store pass
    pitch = bm * 128
    sc_bytes = (bm * (I // 32) + 1023) // 1024 * 1024  # the block's activation scale tile, staged in LDS
    sc_rounds = -(-(sc_bytes // 1024) // nwv)  # DMA rounds of a gathered scale tile
    if gather:
        sc_bytes = sc_rounds * nwv * 1024
    row_b = tn * 2 + 16  # bytes per row of the bf16 output tile: the pad rotates the 16 rows of a store over the banks
    lds = max(nbuf * pitch + (sc_bytes if nbuf else 0), bm * row_b, 16)
    apipe = nbuf > 0 and bm >= 32  # the MFMAs of one row tile run under the LDS read of the next
    st_kw = {"cache_modifier": SC1} if signal else {}
    assert w2r in (0, 1) and (not w2r or (tn in (256, 512) and nbw >= 2 and (nbuf == 0 or apipe)))
    # skip: the dead K rows of GEMM1's live mask (after the rows of ``A``) load out of range (module docstring)
    assert not skip or (w2r and nbuf == 0 and bm == 16 and signal and tn == 256)
    if w2r and nbuf:
        nbw = nbuf  # the weight stages share the activation ring's stages, marks and barriers
    w_off = nbuf * pitch + (sc_bytes if nbuf else 0)  # LDS offset of the weight ring (w2r)
    if w2r:
        cpr = tn // 32  # 16-byte chunks per K row of the tile (whole 128-byte lines from tn 256)
        rsh = max(1, 16 // cpr)  # rows per chunk-rotation step
        wv_bytes = 64 * tn  # one stage: 128 K rows x tn / 2 bytes
        n_wdma = 2 * cpr // nwv  # DMAs per wave and stage (64 lanes x 16 bytes each)
        rows_j = 64 * nwv // cpr  # K rows one DMA round covers
        assert ni % 2 == 0 and n_wdma * nwv * 1024 == wv_bytes and rows_j * cpr * 16 == 1024 * nwv
        lds = max(lds, w_off + nbw * wv_bytes)

    @flyc.jit
    def tile(base, rb, A, AS, W, WS, OUT, IDS, WT, EIDS, NV, m, rows, nmb, ready, done, peer=None):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        mb, nb = rb // (ocols // tn), rb % (ocols // tn)
        nv_raw, e_raw = fx.Int32(NV[0]), fx.Int32(EIDS[mb])  # all four reads are in flight before the first is used
        if const_expr(hot):
            e_prev = fx.Int32(EIDS[(mb > 0).select(mb - 1, mb)])
            e_next = fx.Int32(EIDS[(mb + 1 < nmb).select(mb + 1, mb)])
        nr = fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(nv_raw)))
        expert = fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(e_raw)))

        def run(wcm):
            if const_expr(peers):
                me, pools, ctls = peer[:3]
                pool = _sel(pools, me)
                ar = buffer_ops.create_buffer_resource_from_addr(_raw(pool + TP_Q), num_records_bytes=rows * I)
                sr = buffer_ops.create_buffer_resource_from_addr(_raw(pool + TP_S), num_records_bytes=rows * (I // 32))
            elif const_expr(gather):
                # bytes up to the last route's row of the last block; a padding row reads past it (zeros)
                nrec = ((I // gather - 1) * rows + m * TOPK) * gather
                ar = buffer_ops.create_buffer_resource(A, max_size=False, num_records_bytes=nrec)
                sr = buffer_ops.create_buffer_resource(AS, max_size=False, num_records_bytes=nrec // 32)
            else:
                ar = buffer_ops.create_buffer_resource(A, max_size=False, num_records_bytes=rows * I)
                sr = buffer_ops.create_buffer_resource(AS, max_size=False, num_records_bytes=rows * (I // 32))
            wr = buffer_ops.create_buffer_resource(W, max_size=False, num_records_bytes=ocols * I // 2,
                                                   base_byte_offset=fx.Int64(expert) * (ocols * I // 2))
            sw = buffer_ops.create_buffer_resource(WS, max_size=False, num_records_bytes=ne * ocols * (I // 32))
            if const_expr(sorted_out):
                out = buffer_ops.create_buffer_resource(OUT, max_size=False, num_records_bytes=bm * ocols * 2,
                                                        base_byte_offset=fx.Int64(mb * bm) * (ocols * 2))
                ssq_r = buffer_ops.create_buffer_resource_from_addr(
                    _raw(done + fx.Int64(mb * bm) * ((ocols // tn) * 4)), num_records_bytes=bm * (ocols // tn) * 4)
            else:
                out = buffer_ops.create_buffer_resource(OUT, max_size=False,
                                                        num_records_bytes=m * (1 if rows_out else TOPK) * ocols * 2)
                if const_expr(row_ssq and not peers):
                    ssq_r = buffer_ops.create_buffer_resource_from_addr(
                        _raw(_tensor_addr(OUT) + fx.Int64(m) * (TOPK * H * 2)),
                        num_records_bytes=m * TOPK * (H // SSQ_COLS) * 4)
            ad = [((mb * mr + mi) * (KT2 * 2048) + lane * 16) // 4 for mi in range_constexpr(mr)]
            sd = [(mb * mr + mi) * (KT2 * 16) + l16 for mi in range_constexpr(mr)]
            wd = [((nb * (tn // 16) + wave * ni + j) * KT2 * 1024 + q16 * 256 + l16 * 16) // 4
                  for j in range_constexpr(ni)]
            swd = [((expert * (ocols // 32) + nb * (tn // 32) + (wave * ni + j) // 2) * (KT2 // 2)) * 64 + q16 * 16
                   + l16 for j in range_constexpr(ni)]
            if const_expr(gather):

                def route_off(r, width):
                    """Byte offset of sorted row ``r``'s route in block 0 (``width`` bytes a row), or past the end."""
                    v = fx.Int32(IDS[mb * bm + r])
                    tok = v & 0xFFFFFF
                    return (tok < m).select((tok * TOPK + ((v >> 24) & 255)) * width, nrec // (gather // width))

                # DMA slot d of a stage: rows (d % 2) * 8 + lane // 8 of row tile d // 2, one 128-byte line each
                dma_src = []
                for j in range_constexpr(2 * mr // nwv):
                    d = wave + nwv * j
                    r16 = (d % 2) * 8 + lane // 8
                    dma_src.append(route_off((d // 2) * 16 + r16, gather) + ((lane % 8) ^ (r16 >> 1)) * 16)
                # scale tile: lane chunk n = (nwv q + wave) * 64 + lane of 16 B is chunk n // bm (4 K steps) of row
                # n % bm
                sc_src = []
                for q in range_constexpr(sc_rounds):
                    n = (wave + nwv * q) * 64 + lane
                    c = n // bm
                    c = (c < I // 512).select(c, fx.Int32(I // 512 - 1))
                    k0 = c * 512
                    sc_src.append(route_off(n % bm, gather // 32) + (k0 // gather) * rows * (gather // 32)
                                  + (k0 % gather) // 32)

                def koff(t):
                    b, w = divmod(t * 128, gather)
                    return w if b == 0 else rows * (b * gather) + w

                def issue(t, with_w=True):  # w2r is off with gather (asserted): with_w changes nothing
                    for j in range_constexpr(2 * mr // nwv):
                        _dma(ar, base + (t % nbuf) * pitch + (wave + nwv * j) * 1024, dma_src[j], koff(t))
                    if const_expr(t == 0):
                        for q in range_constexpr(sc_rounds):
                            _dma(sr, base + nbuf * pitch + (q * nwv + wave) * 1024, sc_src[q], 0)
                    fx.rocdl.asyncmark()
            elif const_expr(nbuf):
                # DMA slot d of a stage: row tile d // 2, half d % 2; this wave issues d = wave + nwv j
                dma_src = [((mb * mr + (wave + nwv * j) // 2) * (KT2 * 2048) + ((wave + nwv * j) % 2) * 1024
                            + lane * 16) for j in range_constexpr(2 * mr // nwv)]

                def issue(t, with_w=True):
                    if const_expr(w2r and with_w):
                        issue_w(t)
                    for j in range_constexpr(2 * mr // nwv):
                        _dma(ar, base + (t % nbuf) * pitch + (wave + nwv * j) * 1024, dma_src[j], t * 2048)
                    if const_expr(t == 0):
                        for q in range_constexpr((sc_bytes // 1024 + nwv - 1) // nwv):
                            if const_expr((q + 1) * nwv <= sc_bytes // 1024):
                                _dma(sr, base + nbuf * pitch + (q * nwv + wave) * 1024, lane * 16,
                                     mb * bm * (I // 32) + (q * nwv + wave) * 1024)
                            else:
                                if wave < sc_bytes // 1024 - q * nwv:
                                    _dma(sr, base + nbuf * pitch + (q * nwv + wave) * 1024, lane * 16,
                                         mb * bm * (I // 32) + (q * nwv + wave) * 1024)
                    fx.rocdl.asyncmark()

            if const_expr(w2r):
                sl, cb = (nb * tn) // W2R_SLICE, (nb * tn) % W2R_SLICE  # slice, first column of the tile in it
                wi = fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(wave)))  # scalar: LDS bases (M0)
                # DMA round j of a stage: lane (wave, lane) fills LDS chunk (wave + nwv j) * 64 + lane, i.e. K row
                # r0 + rows_j j, chunk position lane % cpr, from global chunk (position ^ row rotation); rows_j j is a
                # multiple of rsh * cpr, so the rotation and the offset are per lane, the round a constant
                r0 = wi * (64 // cpr) + lane // cpr
                wsrc = (sl * (I * (W2R_SLICE // 2)) + r0 * (W2R_SLICE // 2) + cb // 2
                        + ((lane % cpr) ^ ((r0 // rsh) % cpr)) * 16)
                # transposing reads: lane group q16 reads K rows 32 q16 + l16 (+ 16 for the operand's second half);
                # the row layout swaps the 8-byte halves on rows with bit 5 set, i.e. odd q16
                rr = q16 * 32 + l16
                rot = (rr // rsh) % cpr
                hsw = (q16 & 1) * 8
                trd = [(rr * cpr + ((wi * (ni // 2) + b) ^ rot)) * 16 for b in range_constexpr(ni // 2)]
                tro = [hsw, 8 - hsw]  # byte offset of the 16-column half h of a chunk: (8 h) ^ hsw

                def stage_base(t):
                    return base + w_off + (t % nbw) * wv_bytes

                mv = [None]  # the block's 128 mask dwords, lane L holding dwords 2 L and 2 L + 1 (skip)

                def issue_w(t, masked=False):
                    st = stage_base(t)
                    for j in range_constexpr(n_wdma):
                        src = wsrc
                        if const_expr(masked):
                            # K row 32 j + r0 of step t: bit r0 of the step's dword j (rows_j == 32)
                            d = 4 * t + j
                            mword = fx.Int32(fx.rocdl.readlane(T.i32, _raw(fx.Int32(mv[0][d % 2])),
                                                               _raw(fx.Int32(d // 2))))
                            live = ((mword >> r0) & 1) != fx.Int32(0)
                            src = live.select(wsrc, fx.Int32(0x40000000))
                        _dma(wr, st + (wi + nwv * j) * 1024, src,
                             t * (128 * (W2R_SLICE // 2)) + j * rows_j * (W2R_SLICE // 2), aux=wcm)

                def lds_w(k):
                    st = stage_base(k)
                    out = []
                    for j in range_constexpr(ni):
                        a = st + trd[j // 2] + tro[j % 2]
                        lo, hi = _lds_tr4(a), _lds_tr4(a + 256 * cpr)
                        out.append(Vec.from_elements([lo[0], lo[1], hi[0], hi[1]], fx.Int32))
                    return out

            sbv = [None]  # the weight scales of 2 K steps: one load per column tile

            def load_s(k):
                if const_expr(k % 2 == 0):
                    sbv[0] = [buffer_ops.buffer_load(sw, swd[j], vec_width=1, dtype=fx.Int32,
                                                     soffset_bytes=(k // 2) * 256) for j in range_constexpr(ni)]
                return sbv[0]

            def load_w(k):
                bb = [buffer_ops.buffer_load(wr, wd[j], vec_width=4, dtype=fx.Int32, soffset_bytes=k * 1024,
                                             cache_modifier=wcm) for j in range_constexpr(ni)]
                if const_expr(k % 2 == 0):
                    sbv[0] = [buffer_ops.buffer_load(sw, swd[j], vec_width=1, dtype=fx.Int32,
                                                     soffset_bytes=(k // 2) * 256) for j in range_constexpr(ni)]
                return bb, sbv[0]

            def load_a(k):
                if const_expr(nbuf):
                    return None, None
                aa = [_load8(ar, ad[mi], k * 2048, 1024) for mi in range_constexpr(mr)]
                sa = [_load_u8(sr, sd[mi] * 4 + q16, k * 64) for mi in range_constexpr(mr)]
                return aa, sa

            def lds_sa(k):
                if const_expr(gather):  # GEMM1's scale tile: [4-step chunk][row] 16 bytes
                    sc = nbuf * pitch + (k % 4) * 4
                    return [(fx.Int32(llvm.load(T.i32, _lds_ptr(base, sc + ((k // 4) * bm + mi * 16 + l16) * 16),
                                                alignment=4)) >> (q16 * 8)) & 255 for mi in range_constexpr(mr)]
                return [(fx.Int32(llvm.load(T.i32, _lds_ptr(base, nbuf * pitch + ((mi * KT2 + k) * 16 + l16) * 4),
                                            alignment=4)) >> (q16 * 8)) & 255 for mi in range_constexpr(mr)]

            acc = [[None] * ni for _ in range(mr)]
            epi_ids = [fx.Int32(IDS[mb * bm + rr * rpp + tx // tpr]) for rr in range_constexpr(bm // rpp)]
            if const_expr(peers):
                loc, ep, bail = peer[3], peer[4], peer[5]
                words = _sel(ctls, me) + (TP_READY + fx.Int64(mb) * 32)
            elif const_expr(signal):
                counter = ready + fx.Int64(mb) * READY_STRIDE
                got = _poll(counter)
            npre = 1 if skip else min(nbw - 1, KT2)  # weight stages issued before the wait (dense)
            if const_expr(w2r):
                # the first weight stages and scales are in flight before the wait (dense); with the activation ring
                # their marks are the activation stages' (stage t's group then also holds later weight stages: a
                # conservative wait)
                for t in range_constexpr(npre):
                    issue_w(t)
                    if const_expr(not nbuf):
                        fx.rocdl.asyncmark()
                sring = [load_s(k) for k in range_constexpr(pf)]
            else:
                wring = [load_w(k) for k in range_constexpr(pf)]
            if const_expr(peers):
                _await_words(words, peers, ep + 1, loc + fx.Int64(4 * LOC_ERR), bail, _sel(ctls, me) + TP_ERRW, peers)
            elif const_expr(signal):
                _await(counter, signal, got)
            if const_expr(skip):
                mskr = buffer_ops.create_buffer_resource_from_addr(
                    _raw(_tensor_addr(A) + fx.Int64(rows) * I + fx.Int64(mb) * ((I // 32) * 4)),
                    num_records_bytes=(I // 32) * 4)
                mv[0] = Vec(buffer_ops.buffer_load(mskr, lane * 2, vec_width=2, dtype=fx.Int32))
                for t in range_constexpr(npre, min(nbw - 1, KT2)):
                    issue_w(t, masked=True)
                    fx.rocdl.asyncmark()
            if const_expr(nbuf):
                for t in range_constexpr(nbuf - 1):
                    issue(t, with_w=False)
            aring = [load_a(k) for k in range_constexpr(pf)]

            if const_expr(gather):
                lane_row = (l16 // 8) * 1024 + (l16 % 8) * 128
                lo_off, hi_off = lane_row + (q16 ^ (l16 >> 1)) * 16, lane_row + ((q16 + 4) ^ (l16 >> 1)) * 16
            else:
                lo_off, hi_off = lane * 16, 1024 + lane * 16

            def lds_frag(k, mi):
                st = base + (k % nbuf) * pitch
                return _lds_load8(st, (mi * 2) * 1024 + lo_off, (mi * 2) * 1024 + hi_off)

            wnext = [None]
            if const_expr(apipe):
                fx.rocdl.wait_asyncmark(min(nbuf - 2, KT2 - 1))
                fx.gpu.barrier()
                nxt = lds_frag(0, 0)
                if const_expr(w2r):
                    wnext[0] = lds_w(0)
                issue(nbuf - 1)
            elif const_expr(w2r):
                fx.rocdl.wait_asyncmark(min(nbw - 2, KT2 - 1))
                fx.gpu.barrier()
                wnext[0] = lds_w(0)
                if const_expr(nbw - 1 < KT2):
                    issue_w(nbw - 1, masked=skip)
                    fx.rocdl.asyncmark()
            for k in range_constexpr(KT2):
                if const_expr(nbuf and not apipe):
                    fx.rocdl.wait_asyncmark(min(nbuf - 2, KT2 - 1 - k))
                    fx.gpu.barrier()
                if const_expr(k + pf < KT2):
                    if const_expr(w2r):
                        sring.append(load_s(k + pf))
                    else:
                        wring.append(load_w(k + pf))
                    aring.append(load_a(k + pf))
                if const_expr(w2r):
                    bb, sb = wnext[0], sring.pop(0)
                    if const_expr(not apipe and k + 1 < KT2):
                        # step k + 1's stage has landed in every wave, and every wave has read step k's slot (its
                        # fragments are in registers) before the slot is refilled with step k + nbw
                        fx.rocdl.wait_asyncmark(min(nbw - 2, KT2 - 2 - k))
                        fx.rocdl.s_waitcnt(lgkmcnt=0)
                        fx.gpu.barrier()
                        wnext[0] = lds_w(k + 1)
                        if const_expr(k + nbw < KT2):
                            issue_w(k + nbw, masked=skip)
                            fx.rocdl.asyncmark()
                else:
                    bb, sb = wring.pop(0)
                aa, sa = aring.pop(0)
                if const_expr(nbuf):
                    sa = lds_sa(k)
                if const_expr(apipe):
                    for mi in range_constexpr(mr):
                        cur = nxt
                        # the next row tile's fragment is read while this one's MFMAs run; the last one reads step
                        # k + 1's first, once its stage is in LDS
                        if const_expr(mi + 1 < mr):
                            nxt = lds_frag(k, mi + 1)
                        elif const_expr(k + 1 < KT2):
                            fx.rocdl.wait_asyncmark(min(nbuf - 2, KT2 - 2 - k))
                            fx.rocdl.s_waitcnt(lgkmcnt=0)
                            fx.gpu.barrier()
                            nxt = lds_frag(k + 1, 0)
                            if const_expr(w2r):
                                wnext[0] = lds_w(k + 1)  # bb keeps step k's fragments for the last row tile
                            if const_expr(k + nbuf < KT2):
                                issue(k + nbuf)
                        for j in range_constexpr(ni):
                            acc[mi][j] = _mfma(bb[j], cur, acc[mi][j], sb[j], sa[mi], (k % 2) * 2 + j % 2,
                                               w_first=True)
                else:
                    if const_expr(nbuf):
                        aa = [lds_frag(k, mi) for mi in range_constexpr(mr)]
                        if const_expr(k + nbuf - 1 < KT2):
                            issue(k + nbuf - 1)
                    for mi in range_constexpr(mr):
                        for j in range_constexpr(ni):
                            acc[mi][j] = _mfma(bb[j], aa[mi], acc[mi][j], sb[j], sa[mi],
                                               (k % 2) * 2 + j % 2, w_first=True)
            flat = _hold([acc[mi][j] for mi in range(mr) for j in range(ni)])
            fx.gpu.barrier()
            for mi in range_constexpr(mr):
                for j in range_constexpr(ni):
                    v = Vec(flat[mi * ni + j])
                    lo = Vec.from_elements([v[0], v[1]], fx.Float32).to(fx.BFloat16)
                    hi = Vec.from_elements([v[2], v[3]], fx.Float32).to(fx.BFloat16)
                    col = wave * (16 * ni) + j * 16 + q16 * 4
                    llvm.StoreOp(_raw(Vec.from_elements([lo.bitcast(fx.Int32)[0], hi.bitcast(fx.Int32)[0]], fx.Int32)),
                                 _lds_ptr(base, (mi * 16 + l16) * row_b + col * 2), alignment=8)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            if const_expr(peers):  # built after the K loop
                ssqs = [buffer_ops.create_buffer_resource_from_addr(
                    _raw(_sel(pools, (rb + j) % peers) + TP_SSQ), num_records_bytes=m * TOPK * (H // tn) * 4)
                    for j in range(peers)]
            for rr in range_constexpr(bm // rpp):
                row = rr * rpp + tx // tpr
                packed = epi_ids[rr]
                token, slot = packed & 0xFFFFFF, packed.shrui(fx.Int32(24))
                dst = row if sorted_out else (token if rows_out else token * TOPK + slot)
                col = tx % tpr * 8
                v = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(base, row * row_b + col * 2), alignment=16))
                buffer_ops.buffer_store(v, out, (dst * ocols + nb * tn + col) // 2, mask=token < m, **st_kw)
                if const_expr(sorted_out or row_ssq):
                    sq = fx.Float32(0.0)
                    for j in range_constexpr(4):
                        dw = fx.Int32(v[j])
                        lo, hi = (dw << 16).bitcast(fx.Float32), (dw & fx.Int32(-65536)).bitcast(fx.Float32)
                        sq = fx.math.fma(hi, hi, fx.math.fma(lo, lo, sq))
                    red = tpr if sorted_out else min(tpr, SSQ_COLS // 8)  # lanes per square sum
                    for sh in range_constexpr(red.bit_length() - 1):
                        sq = sq + sq.shuffle_xor(1 << sh, 64)
                    if const_expr(peers):
                        for qp in ssqs:
                            buffer_ops.buffer_store(sq, qp, dst * (H // tn) + me * (ocols // tn) + nb,
                                                    mask=(token < m) & (tx % tpr == 0), cache_modifier=SYS)
                    elif const_expr(sorted_out):
                        buffer_ops.buffer_store(sq, ssq_r, row * (ocols // tn) + nb, mask=(token < m) & (tx % tpr == 0))
                    else:
                        buffer_ops.buffer_store(sq, ssq_r, dst * (H // SSQ_COLS) + nb * (tn // SSQ_COLS)
                                                + tx % tpr // red, mask=(token < m) & (tx % red == 0), **st_kw)
            if const_expr(peers):
                fx.rocdl.s_waitcnt(vmcnt=0)
                fx.gpu.barrier()
                # the block's last tile counts the block; the rank's last block stores the epoch into word [me] of
                # every rank's TP_DONE
                if _last_arriver(loc + fx.Int64(4 * LOC_G2C) + fx.Int64(mb) * 64, ocols // tn) == 1:
                    if _last_arriver(loc + fx.Int64(4 * LOC_BRET), nr // bm) == 1:
                        _signal_words(ctls, rb, fx.Int64(TP_DONE) + fx.Int64(me) * 4, ep + 1)
            elif const_expr(signal):
                fx.rocdl.s_waitcnt(vmcnt=0)
                fx.gpu.barrier()
                if const_expr(combine):
                    _retire_block(counter, ocols // tn, done)
                else:
                    _retire(counter, ocols // tn)

        if mb * bm < nr:
            # an expert with several blocks reads its weights once per block: cached loads let concurrent blocks
            # share them in L2, a lone block streams them non-temporally
            if const_expr(hot):
                has_prev = (mb > 0) & (e_prev == e_raw)
                has_next = ((mb + 1) * bm < nr) & (e_next == e_raw)
                if has_prev | has_next:
                    run(0)
                else:
                    run(2)
            else:
                run(2)

    return tile, lds


@functools.cache
def _combine_split_tile(*, ne=E):
    """The combine body (``_combine_tile``'s arguments, ``wid`` in place of ``tok0``) of workgroup ``wid``: token
    ``wid // COMBINE_SPLIT``, columns ``[wid % COMBINE_SPLIT * 2048, + 2048)``. A slot's rstd sums the 64 square sums
    GEMM2 stored for its row (``tn2`` 128); the rest is ``_combine_tile``'s math, in its order."""
    cols = 8
    assert H // COMBINE_SPLIT == THREADS * cols
    npart = H // SSQ_COLS

    def unpack(raw):
        out = []
        for j in range_constexpr(cols // 2):
            dw = fx.Int32(raw[j])
            out += [(dw << 16).bitcast(fx.Float32), (dw & fx.Int32(-65536)).bitcast(fx.Float32)]
        return out

    @flyc.jit
    def tile(base, wid, TID, TW, SCALE, SLOTS, OUT, m, eps, done, need, n_wg, e_off):
        tx = fx.thread_idx.x
        token = wid // COMBINE_SPLIT
        if token < m:
            got = _poll(done)
            sr = buffer_ops.create_buffer_resource(SLOTS, max_size=False, num_records_bytes=m * TOPK * H * 2)
            qr = buffer_ops.create_buffer_resource_from_addr(_raw(_tensor_addr(SLOTS) + fx.Int64(m) * (TOPK * H * 2)),
                                                             num_records_bytes=m * TOPK * npart * 4)
            outr = buffer_ops.create_buffer_resource(OUT, max_size=False, num_records_bytes=m * H * 2)
            scr = buffer_ops.create_buffer_resource(SCALE, max_size=False, num_records_bytes=ne * H * 4)
            routed, experts, weights = [], [], []
            for s in range_constexpr(TOPK):
                e_s = fx.Int32(TID[token * TOPK + s]) - e_off
                ok_s = (e_s >= 0) & (e_s < ne)
                routed.append(ok_s)
                experts.append(ok_s.select(e_s, fx.Int32(0)))
                weights.append(fx.Float32(TW[token * TOPK + s]))
            ps, pj = tx // 32, tx % 32  # 32 lanes per slot, two square sums each
            e_q = fx.Int32(TID[token * TOPK + ps]) - e_off
            ok_q = (e_q >= 0) & (e_q < ne)
            _await(done, need, got, 20)
            q0 = (token * TOPK + ps) * npart + pj
            tot = (fx.Float32(buffer_ops.buffer_load(qr, q0, vec_width=1, dtype=fx.Float32, mask=ok_q))
                   + fx.Float32(buffer_ops.buffer_load(qr, q0 + npart // 2, vec_width=1, dtype=fx.Float32, mask=ok_q)))
            for sh in range_constexpr(5):
                tot = tot + tot.shuffle_xor(1 << sh, 64)
            if pj == 0:
                llvm.StoreOp(_raw(tot), _lds_ptr(base, ps * 4), alignment=4)
            fx.gpu.barrier()
            rstd = []
            for s in range_constexpr(TOPK):
                t_s = fx.Float32(llvm.load(T.f32, _lds_ptr(base, s * 4), alignment=4))
                r_val = fx.Float32(fx.rocdl.rsq(T.f32, _raw(t_s / fx.Float32(float(H)) + eps)))
                rstd.append(routed[s].select(r_val, fx.Float32(0.0)))
            c = wid % COMBINE_SPLIT * THREADS + tx
            acc = [None] * cols
            for s in range_constexpr(TOPK):
                v = unpack(Vec(buffer_ops.buffer_load(sr, ((token * TOPK + s) * H + c * cols) // 2,
                                                      vec_width=4, dtype=fx.Int32, mask=routed[s])))
                sc_off = (experts[s] * H + c * cols)
                sc = [Vec(buffer_ops.buffer_load(scr, sc_off + h * 4, vec_width=4, dtype=fx.Float32,
                                                 mask=routed[s])) for h in range_constexpr(2)]
                y = [v[j] * rstd[s] * fx.Float32(sc[j // 4][j % 4]) for j in range_constexpr(cols)]
                nb = unpack([Vec.from_elements([y[2 * j], y[2 * j + 1]], fx.Float32).to(fx.BFloat16)
                             .bitcast(fx.Int32)[0] for j in range_constexpr(cols // 2)])
                for j in range_constexpr(cols):
                    t = nb[j] * weights[s]
                    acc[j] = t if s == 0 else acc[j] + t
            packed = [Vec.from_elements([acc[2 * j], acc[2 * j + 1]], fx.Float32).to(fx.BFloat16)
                      .bitcast(fx.Int32)[0] for j in range_constexpr(cols // 2)]
            buffer_ops.buffer_store(Vec.from_elements(packed, fx.Int32), outr, (token * H + c * cols) // 2)
            _retire(done, n_wg)

    return tile, TOPK * 4


@functools.cache
def _combine_tile(*, signal=False, threads=THREADS, step=1, per_wg=1, ne=E):
    """The combine body ``tile(base, tok0, TID, TW, SCALE, SLOTS, OUT, m, eps, done, need, n_wg, e_off)`` of the
    workgroup that
    owns tokens ``tok0``, ``tok0 + step``, ... (``per_wg`` of them; ``base``: ``threads // 64 * 8`` floats of LDS):
    bf16 slots ``[m, 8, 8192]`` -> ``[m, 8192]``. Slot ``s`` of local expert ``e = TID[t, s]`` becomes
    ``bf16(y * rstd * SCALE[e])`` with ``rstd = rsq(mean(y^2) + eps)`` over its row (a fixed reduction tree),
    weighted by ``TW[t, s]`` and summed in slot order in FP32 with one rounding; a slot whose id is outside [0, ne)
    counts as zero.
    ``signal``: waits until ``need`` GEMM2 tiles have counted at ``done``; the last of the ``n_wg`` workgroups resets the
    counters."""
    cols = 8  # bf16 per thread and step
    chunks = H // cols
    assert chunks % threads == 0
    passes = chunks // threads
    waves = threads // 64

    def unpack(raw):
        out = []
        for j in range_constexpr(cols // 2):
            dw = fx.Int32(raw[j])
            out += [(dw << 16).bitcast(fx.Float32), (dw & fx.Int32(-65536)).bitcast(fx.Float32)]
        return out

    @flyc.jit
    def tile(base, tok0, TID, TW, SCALE, SLOTS, OUT, m, eps, done, need, n_wg, e_off):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        if tok0 < m:
            if const_expr(signal):
                got = _poll(done)
            sr = buffer_ops.create_buffer_resource(SLOTS, max_size=False, num_records_bytes=m * TOPK * H * 2)
            outr = buffer_ops.create_buffer_resource(OUT, max_size=False, num_records_bytes=m * H * 2)
            scr = buffer_ops.create_buffer_resource(SCALE, max_size=False, num_records_bytes=ne * H * 4)
            tokens = [tok0 + i * step for i in range_constexpr(per_wg)]
            routed, experts, weights = [], [], []
            for token in tokens:
                ok_t = token < m
                tc = ok_t.select(token, tok0)
                row, er, wr = [], [], []
                for s in range_constexpr(TOPK):
                    e_s = fx.Int32(TID[tc * TOPK + s]) - e_off
                    ok_s = (e_s >= 0) & (e_s < ne) & ok_t
                    row.append(ok_s)
                    er.append(ok_s.select(e_s, fx.Int32(0)))
                    wr.append(fx.Float32(TW[tc * TOPK + s]))
                routed.append(row)
                experts.append(er)
                weights.append(wr)
            if const_expr(signal):
                _await(done, need, got, 20)
            for i in range_constexpr(per_wg):
                token = tokens[i]
                ssq = [fx.Float32(0.0) for _ in range_constexpr(TOPK)]
                for p in range_constexpr(passes):
                    c = tx + p * threads
                    for s in range_constexpr(TOPK):
                        v = unpack(Vec(buffer_ops.buffer_load(sr, ((token * TOPK + s) * H + c * cols) // 2,
                                                              vec_width=4, dtype=fx.Int32, mask=routed[i][s])))
                        for x in v:
                            ssq[s] = fx.math.fma(x, x, ssq[s])
                for s in range_constexpr(TOPK):
                    for sh in range_constexpr(6):
                        ssq[s] = ssq[s] + ssq[s].shuffle_xor(1 << sh, 64)
                if lane == 0:
                    for s in range_constexpr(TOPK):
                        llvm.StoreOp(_raw(ssq[s]), _lds_ptr(base, (wave * TOPK + s) * 4), alignment=4)
                fx.gpu.barrier()
                rstd = []
                for s in range_constexpr(TOPK):
                    tot = fx.Float32(llvm.load(T.f32, _lds_ptr(base, s * 4), alignment=4))
                    for w in range_constexpr(1, waves):
                        tot = tot + fx.Float32(llvm.load(T.f32, _lds_ptr(base, (w * TOPK + s) * 4), alignment=4))
                    r_val = fx.Float32(fx.rocdl.rsq(T.f32, _raw(tot / fx.Float32(float(H)) + eps)))
                    rstd.append(routed[i][s].select(r_val, fx.Float32(0.0)))
                fx.gpu.barrier()  # every wave read the partials before the next token overwrites them
                for p in range_constexpr(passes):
                    c = tx + p * threads
                    acc = [None] * cols
                    for s in range_constexpr(TOPK):
                        v = unpack(Vec(buffer_ops.buffer_load(sr, ((token * TOPK + s) * H + c * cols) // 2,
                                                              vec_width=4, dtype=fx.Int32, mask=routed[i][s])))
                        sc_off = (experts[i][s] * H + c * cols)
                        sc = [Vec(buffer_ops.buffer_load(scr, sc_off + h * 4, vec_width=4, dtype=fx.Float32,
                                                         mask=routed[i][s])) for h in range_constexpr(2)]
                        y = [v[j] * rstd[s] * fx.Float32(sc[j // 4][j % 4]) for j in range_constexpr(cols)]
                        nb = unpack([Vec.from_elements([y[2 * j], y[2 * j + 1]], fx.Float32).to(fx.BFloat16)
                                     .bitcast(fx.Int32)[0] for j in range_constexpr(cols // 2)])
                        for j in range_constexpr(cols):
                            t = nb[j] * weights[i][s]
                            acc[j] = t if s == 0 else acc[j] + t
                    packed = [Vec.from_elements([acc[2 * j], acc[2 * j + 1]], fx.Float32).to(fx.BFloat16)
                              .bitcast(fx.Int32)[0] for j in range_constexpr(cols // 2)]
                    buffer_ops.buffer_store(Vec.from_elements(packed, fx.Int32), outr, (token * H + c * cols) // 2,
                                            mask=token < m)
            if const_expr(signal):
                _retire(done, n_wg)

    return tile, waves * TOPK * 4


@functools.cache
@launcher
def compile_gemm1(*, kw=4, pf=3, bm=16, ni=2, nbuf=0, nwv=4, ne=E, hot=False, ks=1, wpe=0, afull=False, icols=I,
                  route_out=False, xcd=False):
    """``xcd``: the 8 XCDs take contiguous ranges of the valid row blocks (workgroup ``p`` runs block ``(p % 8) * (G //
    8) + p // 8`` of the ``G`` valid tiles, the rest as is), so an expert's blocks share one XCD's L2 instead of
    spreading round-robin."""
    tile, tn, lds = _gemm1_tile(kw=kw, pf=pf, bm=bm, ni=ni, nbuf=nbuf, nwv=nwv, ne=ne, hot=hot, ks=ks, afull=afull,
                                icols=icols, route_out=route_out)
    threads = 64 * nwv
    name = (f"moe_gemm1_a8w4_relu2_mxfp8_h8192_i{icols}_bm{bm}_tn{tn}_kw{kw}_pf{pf}"
            + (f"_ring{nbuf}" if nbuf else "") + (f"_ks{ks}" if ks != 1 else "") + (f"_w{nwv}" if nwv != 4 else "")
            + ("_hot" if hot else "") + (f"_wpe{wpe}" if wpe else "") + ("_afull" if afull else "")
            + (f"_e{ne}_routes" if route_out else "") + ("_xcd" if xcd else ""))

    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, lds, 16]

    @flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def kernel(A: fx.Tensor, AS: fx.Tensor, W: fx.Tensor, WS: fx.Tensor, Q: fx.Tensor, S: fx.Tensor,
               IDS: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor, m: fx.Int32, rows: fx.Int32, nmb: fx.Int32):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        rb = fx.Int32(fx.block_idx.x)
        if const_expr(xcd):
            nv = fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(fx.Int32(NV[0]))))
            f = (nv // bm) * (icols // tn) // 8
            rb = (rb < 8 * f).select((rb % 8) * f + rb // 8, rb)
        tile(fx.Int32(fx.ptrtoint(smem.raw.ptr)), rb, A, AS, W, WS, Q, S, IDS, EIDS, NV, m,
             rows, nmb, fx.Int64(0))

    @flyc.jit
    def launch_gemm1(A: fx.Tensor, AS: fx.Tensor, W: fx.Tensor, WS: fx.Tensor, Q: fx.Tensor, S: fx.Tensor,
                     IDS: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor, m: fx.Int32, rows: fx.Int32, nmb: fx.Int32,
                     stream: fx.Stream):
        kernel(A, AS, W, WS, Q, S, IDS, EIDS, NV, m, rows, nmb).launch(
            grid=(nmb * (icols // tn), 1, 1), block=(threads, 1, 1), stream=stream)
    launch_gemm1.kernel_name = name
    if wpe:
        launch_gemm1.compile_hints = {"waves_per_eu": wpe}
    return launch_gemm1


@functools.cache
@launcher
def compile_gemm2(*, tn=256, bm=16, pf=3, nbuf=0, hot=False, nwv=4, ne=E, ocols=H, gather=0, xcd=False):
    """``xcd``: the 8 XCDs take contiguous ranges of the valid tiles, as ``compile_gemm1``'s. With ``gather``, ``rows``
    is the row stride of the intermediate's K blocks (``_gemm2_tile``)."""
    tile, lds = _gemm2_tile(tn=tn, bm=bm, pf=pf, nbuf=nbuf, hot=hot, nwv=nwv, ne=ne, ocols=ocols, gather=gather)
    threads = 64 * nwv
    name = (f"moe_gemm2_a8w4_slots_h{ocols}_i4096_bm{bm}_tn{tn}_pf{pf}" + (f"_ring{nbuf}" if nbuf else "")
            + ("_hot" if hot else "") + (f"_w{nwv}" if nwv != 4 else "")
            + (f"_e{ne}_gather{gather}" if gather else "") + ("_xcd" if xcd else ""))

    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, lds, 16]

    @flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def kernel(A: fx.Tensor, AS: fx.Tensor, W: fx.Tensor, WS: fx.Tensor, OUT: fx.Tensor, IDS: fx.Tensor,
               WT: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor, m: fx.Int32, rows: fx.Int32, nmb: fx.Int32):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        rb = fx.Int32(fx.block_idx.x)
        if const_expr(xcd):
            nv = fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(fx.Int32(NV[0]))))
            f = (nv // bm) * (ocols // tn) // 8
            rb = (rb < 8 * f).select((rb % 8) * f + rb // 8, rb)
        tile(fx.Int32(fx.ptrtoint(smem.raw.ptr)), rb, A, AS, W, WS, OUT, IDS, WT, EIDS, NV, m,
             rows, nmb, fx.Int64(0), fx.Int64(0))

    @flyc.jit
    def launch_gemm2(A: fx.Tensor, AS: fx.Tensor, W: fx.Tensor, WS: fx.Tensor, OUT: fx.Tensor, IDS: fx.Tensor,
                     WT: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor, m: fx.Int32, rows: fx.Int32, nmb: fx.Int32,
                     stream: fx.Stream):
        kernel(A, AS, W, WS, OUT, IDS, WT, EIDS, NV, m, rows, nmb).launch(
            grid=(nmb * (ocols // tn), 1, 1), block=(threads, 1, 1), stream=stream)
    launch_gemm2.kernel_name = name
    return launch_gemm2


@functools.cache
@launcher
def compile_combine(*, ne=E, threads=THREADS):
    """The combine alone; ``threads`` sets its reduction tree, so it matches the fused launch with as many waves."""
    tile, lds = _combine_tile(threads=threads, ne=ne)

    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, lds, 16]

    @flyc.kernel(name=f"moe_combine_rmsnorm_slots_h8192_top8_t{threads}", known_block_size=[threads, 1, 1])
    def kernel(TID: fx.Tensor, TW: fx.Tensor, SCALE: fx.Tensor, SLOTS: fx.Tensor, OUT: fx.Tensor, m: fx.Int32,
               eps_bits: fx.Int32):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tile(fx.Int32(fx.ptrtoint(smem.raw.ptr)), fx.Int32(fx.block_idx.x), TID, TW, SCALE, SLOTS, OUT, m,
             eps_bits.bitcast(fx.Float32), fx.Int64(0), fx.Int32(0), fx.Int32(0), fx.Int32(0))

    @flyc.jit
    def launch_combine(TID: fx.Tensor, TW: fx.Tensor, SCALE: fx.Tensor, SLOTS: fx.Tensor, OUT: fx.Tensor,
                       m: fx.Int32, eps_bits: fx.Int32, stream: fx.Stream):
        kernel(TID, TW, SCALE, SLOTS, OUT, m, eps_bits).launch(grid=(m, 1, 1), block=(threads, 1, 1), stream=stream)
    return launch_combine


@functools.cache
@launcher
def compile_experts(*, bm, kw, pf1, ni, nb1, tn2, pf2, nb2, hot=False, nwv=4, cw=1, rows_out=False, ne=E,
                    hot1=False, split=False, w2r=0, nbw=3, skip=False):
    """GEMM1, GEMM2 and the combine in one launch (module docstring); ``rows_out``: no combine, ``OUT`` holds the
    unweighted rows in input row order; ``split``: ``COMBINE_SPLIT`` combine workgroups per token (at most
    ``COMBINE_WGS // COMBINE_SPLIT`` tokens; ``SLOTS`` holds the square sums after the slot rows)."""
    threads = 64 * nwv
    g1, tn1, lds1 = _gemm1_tile(kw=kw, pf=pf1, bm=bm, ni=ni, nbuf=nb1, signal=True, nwv=nwv, ne=ne, hot=hot1,
                                mask_out=skip)
    n_ready = I // tn1
    g2, lds2 = _gemm2_tile(tn=tn2, bm=bm, pf=pf2, nbuf=nb2, signal=n_ready, rows_out=rows_out, combine=not rows_out,
                           hot=hot, nwv=nwv, ne=ne, row_ssq=split, w2r=w2r, nbw=nbw, skip=skip)
    if split:
        assert cw == 1 and threads == THREADS and tn2 % SSQ_COLS == 0 and not rows_out
        cm, ldsc = _combine_split_tile(ne=ne)
    else:
        cm, ldsc = _combine_tile(signal=True, threads=threads, step=COMBINE_WGS, per_wg=cw, ne=ne)
    lds = max(lds1, lds2, ldsc)
    c1, c2 = I // tn1, H // tn2
    name = (f"moe_experts_a8w4_relu2_norm_h8192_i4096_bm{bm}_g1_tn{tn1}_kw{kw}_pf{pf1}_r{nb1}_g2_tn{tn2}_pf{pf2}_r{nb2}"
            + ("_hot" if hot else "") + ("_hot1" if hot1 else "") + (f"_w{nwv}" if nwv != 4 else "")
            + (f"_c{cw}" if cw != 1 else "")
            + ("_rows" if rows_out else "") + ("_split" if split else "")
            + (f"_w2r{w2r}s{nbw}" if w2r else "") + ("_skip" if skip else ""))

    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, lds, 16]

    @flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def kernel(A: fx.Tensor, AS: fx.Tensor, W13: fx.Tensor, WS13: fx.Tensor, Q: fx.Tensor, S: fx.Tensor,
               W2: fx.Tensor, WS2: fx.Tensor, SLOTS: fx.Tensor, OUT: fx.Tensor, TID: fx.Tensor, TW: fx.Tensor,
               SCALE: fx.Tensor, IDS: fx.Tensor, WT: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor, READY: fx.Tensor,
               m: fx.Int32, rows: fx.Int32, nmb: fx.Int32, eps_bits: fx.Int32, e_off: fx.Int32):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        base = fx.Int32(fx.ptrtoint(smem.raw.ptr))
        bid = fx.Int32(fx.block_idx.x)
        ready = _tensor_addr(READY)
        done = ready + fx.Int64(nmb) * READY_STRIDE
        live = fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(fx.Int32(NV[0])))) // bm
        n1 = live * c1
        n2 = live * c2
        if bid < n1:
            g1(base, bid, A, AS, W13, WS13, Q, S, IDS, EIDS, NV, m, rows, nmb, ready)
        else:
            if bid < n1 + n2:
                g2(base, bid - n1, Q, S, W2, WS2, OUT if rows_out else SLOTS, IDS, WT, EIDS, NV, m, rows, nmb, ready,
                   done)
            else:
                if const_expr(not rows_out) & (bid >= nmb * (c1 + c2)):
                    cm(base, bid - nmb * (c1 + c2), TID, TW, SCALE, SLOTS, OUT, m, eps_bits.bitcast(fx.Float32), done,
                       fx.Int32(NV[0]) // bm,
                       m * COMBINE_SPLIT if const_expr(split) else (m < COMBINE_WGS).select(m, fx.Int32(COMBINE_WGS)),
                       e_off)

    @flyc.jit
    def launch_experts(A: fx.Tensor, AS: fx.Tensor, W13: fx.Tensor, WS13: fx.Tensor, Q: fx.Tensor, S: fx.Tensor,
                       W2: fx.Tensor, WS2: fx.Tensor, SLOTS: fx.Tensor, OUT: fx.Tensor, TID: fx.Tensor, TW: fx.Tensor,
                       SCALE: fx.Tensor, IDS: fx.Tensor, WT: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor,
                       READY: fx.Tensor, m: fx.Int32, rows: fx.Int32, nmb: fx.Int32, eps_bits: fx.Int32,
                       e_off: fx.Int32, stream: fx.Stream):
        kernel(A, AS, W13, WS13, Q, S, W2, WS2, SLOTS, OUT, TID, TW, SCALE, IDS, WT, EIDS, NV, READY, m, rows, nmb,
               eps_bits, e_off).launch(
            grid=(nmb * (c1 + c2) + (0 if rows_out else COMBINE_WGS), 1, 1), block=(threads, 1, 1), stream=stream)
    launch_experts.kernel_name = name
    return launch_experts


@flyc.jit
def _quant_tile(row, X, XQ, XS, m):
    """bf16 row ``row`` of ``X`` ``[m, 8192]`` -> e4m3 codes and row-major e8m0 per 32 columns (``_e8m0``: the rule
    of ``reference.quantize_mxfp8``); a thread owns 8 columns, four threads one scale group."""
    tx = fx.thread_idx.x
    xr = buffer_ops.create_buffer_resource(X, max_size=False, num_records_bytes=m * H * 2)
    qr = buffer_ops.create_buffer_resource(XQ, max_size=False, num_records_bytes=m * H)
    sr = buffer_ops.create_buffer_resource(XS, max_size=False, num_records_bytes=m * (H // 32))
    chunks = H // 8
    for p in range_constexpr((chunks + THREADS - 1) // THREADS):
        c = tx + p * THREADS
        ok = c < chunks
        raw = Vec(buffer_ops.buffer_load(xr, (row * H + c * 8) // 2, vec_width=4, dtype=fx.Int32, mask=ok))
        v = []
        for j in range_constexpr(4):
            dw = fx.Int32(raw[j])
            v += [(dw << 16).bitcast(fx.Float32), (dw & fx.Int32(-65536)).bitcast(fx.Float32)]
        amax = fx.math.absf(v[0])
        for j in range_constexpr(1, 8):
            z = fx.math.absf(v[j])
            amax = (amax > z).select(amax, z)
        for sh in range_constexpr(2):
            z = amax.shuffle_xor(1 << sh, 64)
            amax = (amax > z).select(amax, z)
        e = _e8m0(amax)
        scale = (e << 23).bitcast(fx.Float32)
        lo = _fp8(_fp8(fx.Int32(0), v[0], v[1], scale, False), v[2], v[3], scale, True)
        hi = _fp8(_fp8(fx.Int32(0), v[4], v[5], scale, False), v[6], v[7], scale, True)
        buffer_ops.buffer_store(Vec.from_elements([lo, hi], fx.Int32), qr, (row * H + c * 8) // 4, mask=ok)
        buffer_ops.buffer_store(e.to(fx.Int8), sr, row * (H // 32) + c // 4, offset_is_bytes=True,
                                mask=ok & (tx % 4 == 0))


# The ring placement (``compile_sort(ring=True)``): rank r holds block r of the RING_E experts and copies of some of
# block r - 1's experts in local slots RING_BLOCK.. . Its int32 table: the half in force (T_PHASE); per half and layer
# each block's copied experts as a mask (T_MASK) and the copy slot of each expert of block r - 1 (T_SLOT, -1: none);
# per layer the counts of picked experts the rank ran (T_COUNT; the host sums them over the ranks). The serving host
# owns the copies and both halves.
RING_E, RING_NB = 256, 8
RING_BLOCK = RING_E // RING_NB
RING_LAYERS = 64
T_PHASE, T_MASK = 64, 128
T_SLOT = T_MASK + 2 * RING_LAYERS * RING_NB
T_COUNT = T_SLOT + 2 * RING_LAYERS * RING_BLOCK
T_WORDS = T_COUNT + RING_LAYERS * RING_E
# ceil(2^16 / d): floor(x M_d / 2^16) = floor(x / d) for x < 2^13
_RCP16 = {d: -(-(1 << 16) // d) for d in range(2, RING_NB + 1)}


def _ctpop64(v):
    return fx.Int32(fx.Int64(llvm.call_intrinsic(T.i64, "llvm.ctpop.i64", [fx.Int64(v).ir_value()], [], [])))


def _bpermute(src_lane, v):
    return fx.Int32(fx.rocdl.ds_bpermute(T.i32, fx.Int32(src_lane) * 4, fx.Int32(v)))


def _ballot(pred):
    return fx.Int64(fx.rocdl.ballot(T.i64, fx.as_ir_value(pred)))


@flyc.jit
def _ring_plan(smem, RING, tids, n_pairs, e_off, layer, tx, wave):
    """``smem.emap[e]``: the local slot that runs global expert e on this rank, -1 where another rank does. Of block
    b's picked experts with a copy, the ``moved[b]`` highest-indexed run on rank b + 1, the rest of its picks on rank
    b; ``moved`` is the smallest flow on the ring whose busiest rank reaches the min-max bound: the smallest T from
    Tm (the largest of ceil(arc / min(n + 1, ranks)) over every arc of n consecutive blocks) whose minimal flow (the
    largest arc excess over n T, at least 0) fits each block's copied picks; none within 8: nothing moves. Adds the
    picked experts this rank runs to ``layer``'s counts (summed over the ranks: the step's picks)."""
    nb, blk_e = RING_NB, RING_BLOCK
    flag, pv = smem.flag.ptr, smem.pv.ptr
    # both halves' words, issued ahead of the barriers; the half in force picks after
    lane = tx % 64
    blk = lane % nb
    i = tx % blk_e
    mw = [fx.Int32(RING[T_MASK + (q * RING_LAYERS + layer) * nb + blk]) for q in range_constexpr(2)]
    sw = [fx.Int32(RING[T_SLOT + (q * RING_LAYERS + layer) * blk_e + i]) for q in range_constexpr(2)]
    half = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.as_ir_value(fx.Int32(RING[T_PHASE]))))
    flag[tx] = 0
    fx.gpu.barrier()
    for k, e in enumerate(tids):
        if (tx + k * THREADS < n_pairs) & (e >= 0) & (e < RING_E):  # padding rows carry -1
            flag[e] = 1
    fx.gpu.barrier()
    rank = e_off // blk_e
    prev = (rank + (nb - 1)) % nb
    h1 = half == 1
    if wave == 0:
        words = [_ballot(fx.Int32(flag[lane + 64 * j]) != 0) for j in range_constexpr(RING_E // 64)]

        def block_mask(b):
            w = words[0]
            for j in range_constexpr(1, RING_E // 64):
                w = ((b // 2) == j).select(words[j], w)
            return (w >> fx.Int64((b % 2) * blk_e)) & fx.Int64((1 << blk_e) - 1)

        hw = h1.select(mw[1], mw[0])
        hmask = fx.Int64(fx.Uint32(hw))
        bm = block_mask(blk)
        cap = _ctpop64(bm & hmask)
        pinc = _wave_incl_scan((lane < 2 * nb).select(_ctpop64(bm), fx.Int32(0)))
        n = lane // nb + 1
        arc = _bpermute(blk + nb, pinc) - _bpermute(blk + nb - n, pinc)
        rcp = fx.Int32(_RCP16[nb])
        for d in range_constexpr(2, nb):
            rcp = (n + 1 == d).select(fx.Int32(_RCP16[d]), rcp)
        reach = fx.min(n + 1, fx.Int32(nb))
        tm = ((arc + reach - 1) * rcp) >> 16
        for off in range_constexpr(6):
            tm = fx.max(tm, _bpermute(lane ^ (1 << off), tm))
        moved = fx.Int32(0)
        for t in range_constexpr(7, -1, -1):
            v = arc - n * (tm + t)
            for off in range_constexpr(3, 6):
                v = fx.max(v, _bpermute(lane ^ (1 << off), v))
            v = fx.max(v, fx.Int32(0))
            ok = _ballot(v > cap) == fx.Int64(0)
            moved = ok.select(v, moved)
        own_m, prev_m = block_mask(rank), block_mask(prev)
        own_h = fx.Int64(fx.Uint32(fx.Int32(fx.rocdl.readlane(T.i32, fx.as_ir_value(hw), fx.as_ir_value(rank)))))
        prev_h = fx.Int64(fx.Uint32(fx.Int32(fx.rocdl.readlane(T.i32, fx.as_ir_value(hw), fx.as_ir_value(prev)))))
        own_mv = fx.Int32(fx.rocdl.readlane(T.i32, fx.as_ir_value(moved), fx.as_ir_value(rank)))
        prev_mv = fx.Int32(fx.rocdl.readlane(T.i32, fx.as_ir_value(moved), fx.as_ir_value(prev)))
        if lane == 0:
            pv[0] = fx.Int32(own_m & own_h)
            pv[1] = fx.Int32(prev_m & prev_h)
            pv[2] = own_mv
            pv[3] = prev_mv
    fx.gpu.barrier()
    # one thread an expert (THREADS == RING_E)
    b = tx // blk_e
    own_hm, prev_hm = fx.Int64(fx.Uint32(fx.Int32(pv[0]))), fx.Int64(fx.Uint32(fx.Int32(pv[1])))
    above = fx.Int64(i + 1)
    mv_own = (((own_hm >> fx.Int64(i)) & fx.Int64(1)) != fx.Int64(0)) & (_ctpop64(own_hm >> above) < fx.Int32(pv[2]))
    mv_prev = (((prev_hm >> fx.Int64(i)) & fx.Int64(1)) != fx.Int64(0)) & (
        _ctpop64(prev_hm >> above) < fx.Int32(pv[3]))
    slot = h1.select(sw[1], sw[0])
    m1 = (b == prev).select(mv_prev.select(blk_e + slot, fx.Int32(-1)), fx.Int32(-1))
    mine = (b == rank).select(mv_own.select(fx.Int32(-1), i), m1)
    smem.emap.ptr[tx] = mine
    if (fx.Int32(flag[tx]) != 0) & (mine >= 0):
        _atomic_agent(llvm.AtomicBinOp.add, _tensor_addr(RING) + fx.Int64(T_COUNT + layer * RING_E + tx) * 4, 1)
    fx.gpu.barrier()


@functools.cache
@launcher
def compile_sort(*, block_m, max_tokens, quant=False, ne=E, ring=False):
    """Workgroup 0: histogram, padded-count scan and placement of at most ``max_tokens * 8`` pairs into blocks of
    ``block_m`` rows. Outputs: ``ids[row] = token | slot << 24`` (padding rows: token ``n_tokens``), ``w[row]``
    (padding 0), ``eids[block]``, ``nv[0]`` = padded row count. Rows of an expert come out in LDS-atomic arrival
    order; a pair owns its GEMM2 output row, so the order cannot change any bit. ``quant``: workgroups 1..n_tokens
    quantize the bf16 activation rows ``X`` into ``XQ`` / ``XS`` (``_quant_tile``) in the same launch. ``ring``: ids
    are global; workgroup 0 first plans the step's ring placement from the table ``RING`` of MoE layer ``layer``
    (``_ring_plan``; rank ``e_off // RING_BLOCK``), writes every pair's local slot (-1: another rank runs it) to ``RID``
    and adds the picked experts it runs to the layer's counts."""
    assert block_m in (16, 32, 64, 128)
    pairs = max_tokens * TOPK
    ppt = (pairs + THREADS - 1) // THREADS
    assert ne <= NE_MAX
    nb = max_blocks(max_tokens, block_m, ne)
    ms = nb * block_m
    shift = block_m.bit_length() - 1
    name = f"moe_sort_e{ne}_top8_bm{block_m}_ppt{ppt}" + ("_quant" if quant else "") + ("_ring" if ring else "")

    @fx.struct
    class Shared:
        count: fx.Array[fx.Int32, NE_MAX + 1]
        start: fx.Array[fx.Int32, 64]
        nvs: fx.Array[fx.Int32, 4]
        ids: fx.Array[fx.Int32, ms + 1]
        wts: fx.Array[fx.Int32, ms + 1]
        blk: fx.Array[fx.Int32, nb + 1]
        flag: fx.Array[fx.Int32, RING_E if ring else 1]
        emap: fx.Array[fx.Int32, RING_E if ring else 1]
        pv: fx.Array[fx.Int32, 4 if ring else 1]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(TID: fx.Tensor, TW: fx.Tensor, IDS: fx.Tensor, WT: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor,
               X: fx.Tensor, XQ: fx.Tensor, XS: fx.Tensor, RING: fx.Tensor, RID: fx.Tensor,
               n_tok: fx.Int32, e_off: fx.Int32, layer: fx.Int32):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx = fx.thread_idx.x
        bid = fx.Int32(fx.block_idx.x)
        if bid == 0:
            lane = tx % 64
            wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
            count, start, ids, wts, blk = smem.count.ptr, smem.start.ptr, smem.ids.ptr, smem.wts.ptr, smem.blk.ptr
            n_pairs = n_tok * TOPK
            ids_r = buffer_ops.create_buffer_resource(IDS, max_size=False, num_records_bytes=ms * 4)
            w_r = buffer_ops.create_buffer_resource(WT, max_size=False, num_records_bytes=ms * 4)
            e_r = buffer_ops.create_buffer_resource(EIDS, max_size=False, num_records_bytes=nb * 4)
            pr = []
            if const_expr(ring):
                tids = []
                for k in range_constexpr(ppt):
                    p = tx + k * THREADS
                    tids.append(fx.Int32(TID[(p < n_pairs).select(p, n_pairs - 1)]))
                _ring_plan(smem, RING, tids, n_pairs, e_off, layer, tx, wave)
            for k in range_constexpr(ppt):
                p = tx + k * THREADS
                pc = (p < n_pairs).select(p, n_pairs - 1)
                if const_expr(ring):
                    live = (tids[k] >= 0) & (tids[k] < RING_E)
                    e_p = live.select(fx.Int32(smem.emap.ptr[live.select(tids[k], fx.Int32(0))]), fx.Int32(-1))
                    if p < n_pairs:
                        RID[p] = e_p
                else:
                    e_p = fx.Int32(TID[pc]) - e_off
                valid = (p < n_pairs) & (e_p >= 0) & (e_p < ne)  # an id outside [0, ne) is not routed here
                pr.append((p, valid, e_p, fx.Float32(TW[pc])))
            for j in range_constexpr((ms + 1 + THREADS - 1) // THREADS):
                r = tx + j * THREADS
                if r < ms + 1:
                    ids[r] = n_tok
                    wts[r] = 0
            if tx < NE_MAX + 1:
                count[tx] = 0
            fx.gpu.barrier()
            ranks = [_lds_atomic_add_i32(count + v.select(e, fx.Int32(ne)), 1) for _, v, e, _w in pr]
            fx.gpu.barrier()
            if wave == 0:
                c = (lane < ne).select(fx.Int32(count[lane]), fx.Int32(0))
                padded = (c + (block_m - 1)) & ~(block_m - 1)
                end = _wave_incl_scan(padded)
                start[lane] = end - padded
                if lane == 63:
                    NV[0] = end
                    smem.nvs.ptr[0] = end
            fx.gpu.barrier()
            for k, (p, valid, e, w) in enumerate(pr):
                r = valid.select(fx.Int32(start[valid.select(e, fx.Int32(0))]) + ranks[k], fx.Int32(ms))
                ids[r] = ((p // TOPK) & 0x00FFFFFF) | ((p % TOPK) << 24)
                wts[r] = w.bitcast(fx.Int32)
                first = valid & ((r & (block_m - 1)) == 0)
                blk[first.select(r >> shift, fx.Int32(nb))] = e
            fx.gpu.barrier()
            nv = fx.Int32(smem.nvs.ptr[0])
            for j in range_constexpr((ms + THREADS - 1) // THREADS):
                r = tx + j * THREADS
                buffer_ops.buffer_store(fx.Int32(ids[r]), ids_r, r, mask=r < nv)
                buffer_ops.buffer_store(fx.Int32(wts[r]), w_r, r, mask=r < nv)
            for j in range_constexpr((nb + THREADS - 1) // THREADS):
                b = tx + j * THREADS
                buffer_ops.buffer_store(fx.Int32(blk[b]), e_r, b, mask=b < (nv >> shift))
        else:
            if const_expr(quant):
                _quant_tile(bid - 1, X, XQ, XS, n_tok)

    @flyc.jit
    def launch_sort(TID: fx.Tensor, TW: fx.Tensor, IDS: fx.Tensor, WT: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor,
                    X: fx.Tensor, XQ: fx.Tensor, XS: fx.Tensor, RING: fx.Tensor, RID: fx.Tensor,
                    n_tok: fx.Int32, e_off: fx.Int32, layer: fx.Int32, stream: fx.Stream):
        kernel(TID, TW, IDS, WT, EIDS, NV, X, XQ, XS, RING, RID, n_tok, e_off, layer).launch(
            grid=((1 + n_tok) if quant else 1, 1, 1), block=(THREADS, 1, 1), stream=stream)
    launch_sort.kernel_name = name
    return launch_sort


# ---------------------------------------------------------------- tensor-parallel fused launch
def _tp_unpack(raw, n):
    out = []
    for j in range_constexpr(n):
        dw = fx.Int32(raw[j])
        out += [(dw << 16).bitcast(fx.Float32), (dw & fx.Int32(-65536)).bitcast(fx.Float32)]
    return out


@functools.cache
def _combine_tp_tile(*, peers, tn2, shared):
    """Combine ``tile(base, wid, TID, TW, SCALE, SLOTS, SHARED, SHSCALE, OUT, m, eps, need, peer)`` of a
    tensor-parallel rank: workgroup ``wid`` takes token ``wid // cs``, the rank's columns ``me * H / peers + (wid % cs)
    * THREADS * 4 ..``. Once every rank's ``TP_DONE`` word is the call's: each slot's rstd from the
    ``H / tn2`` square-sum partials (rank-major, in order), ``bf16(y * rstd * scale)`` weighted and summed in slot order
    (``_combine_split_tile``'s math), rounded; with ``shared``, plus the shared expert's normed term ``bf16(s / rms *
    shared_scale)`` (rms from the ranks' partials at ``TP_SHSSQ``) and rounded again. The bf16 columns go to every
    rank's landing rows (``TP_LAND``), then the epoch into every rank's ``TP_LANDW`` word of (token, rank, part); once
    every rank's columns of the token landed, the workgroup copies its share of the whole row to ``OUT``. Ranks whose
    routing hash differs set the sticky error. The call's last workgroup bumps the epoch."""
    n2 = H // peers
    cols = 4
    cs = n2 // (THREADS * cols)
    assert cs >= 1 and cs * THREADS * cols == n2
    npart = H // tn2
    assert npart <= 64 and THREADS % 32 == 0
    rcols = H // (cs * THREADS)  # columns of the landed row each thread copies (16-byte chunks)
    assert rcols % 8 == 0

    @flyc.jit
    def tile(base, wid, TID, TW, SCALE, SLOTS, SHARED, SHSCALE, OUT, m, eps, live, peer):
        me, pools, ctls = peer[:3]
        loc, ep, bail = peer[3], peer[4], peer[5]
        err = loc + fx.Int64(4 * LOC_ERR)
        tx = fx.thread_idx.x
        token = wid // cs
        part = wid % cs
        ctl = _sel(ctls, me)
        if (wid == 0) & (live == 0):  # no block routed here: no GEMM2 tile publishes the rank's TP_DONE word
            _signal_words(ctls, wid, fx.Int64(TP_DONE) + fx.Int64(me) * 4, ep + 1)
        if token < m:
            pool = _sel(pools, me)
            sr = buffer_ops.create_buffer_resource(SLOTS, max_size=False, num_records_bytes=m * TOPK * n2 * 2)
            qr = buffer_ops.create_buffer_resource_from_addr(_raw(pool + TP_SSQ),
                                                             num_records_bytes=m * TOPK * npart * 4)
            scr = buffer_ops.create_buffer_resource(SCALE, max_size=False, num_records_bytes=TP_E * H * 4)
            routed, experts, weights = [], [], []
            for s in range_constexpr(TOPK):
                e_s = fx.Int32(TID[token * TOPK + s])
                ok_s = (e_s >= 0) & (e_s < TP_E)
                routed.append(ok_s)
                experts.append(ok_s.select(e_s, fx.Int32(0)))
                weights.append(fx.Float32(TW[token * TOPK + s]))
            ps, pj = tx // 32, tx % 32
            e_q = fx.Int32(TID[token * TOPK + ps])
            ok_q = (e_q >= 0) & (e_q < TP_E) & (ps < TOPK)
            _await_words(ctl + TP_DONE, peers, ep + 1, err, bail, ctl + TP_ERRW, peers)
            if (tx == 0) & (bail == 0):
                # every rank sorted the same routes: its hash (sort launch, ordered before its TP_DONE word)
                h_me = _load_sys(ctl + TP_HASH + fx.Int64(me) * 4)
                for j in range_constexpr(peers):
                    if _load_sys(ctl + (TP_HASH + 4 * j)) != h_me:
                        _atomic_agent(llvm.AtomicBinOp.add, err, 1)
            q0 = (token * TOPK + ps) * npart + pj
            tot = fx.Float32(buffer_ops.buffer_load(qr, q0, vec_width=1, dtype=fx.Float32, mask=ok_q & (pj < npart),
                                                    cache_modifier=SYS))
            if const_expr(npart > 32):
                tot = tot + fx.Float32(buffer_ops.buffer_load(qr, q0 + 32, vec_width=1, dtype=fx.Float32,
                                                              mask=ok_q & (pj + 32 < npart), cache_modifier=SYS))
            for sh in range_constexpr(5):
                tot = tot + tot.shuffle_xor(1 << sh, 64)
            if pj == 0:
                llvm.StoreOp(_raw(tot), _lds_ptr(base, ps * 4), alignment=4)
            if const_expr(shared):
                hr = buffer_ops.create_buffer_resource_from_addr(_raw(pool + TP_SHSSQ),
                                                                 num_records_bytes=m * 8 * 4)
                if tx < 64:
                    hs = fx.Float32(buffer_ops.buffer_load(hr, token * 8 + tx, vec_width=1, dtype=fx.Float32,
                                                           mask=tx < peers, cache_modifier=SYS))
                    for sh in range_constexpr(3):
                        hs = hs + hs.shuffle_xor(1 << sh, 64)
                    if tx == 0:
                        llvm.StoreOp(_raw(hs), _lds_ptr(base, TOPK * 4), alignment=4)
            fx.gpu.barrier()
            rstd = []
            for s in range_constexpr(TOPK):
                t_s = fx.Float32(llvm.load(T.f32, _lds_ptr(base, s * 4), alignment=4))
                r_val = fx.Float32(fx.rocdl.rsq(T.f32, _raw(t_s / fx.Float32(float(H)) + eps)))
                rstd.append(routed[s].select(r_val, fx.Float32(0.0)))
            c = wid % cs * THREADS + tx  # the rank's 4-column group
            acc = [None] * cols
            for s in range_constexpr(TOPK):
                v = _tp_unpack(Vec(buffer_ops.buffer_load(sr, ((token * TOPK + s) * n2 + c * cols) // 2,
                                                          vec_width=cols // 2, dtype=fx.Int32, mask=routed[s])),
                               cols // 2)
                sc = Vec(buffer_ops.buffer_load(scr, experts[s] * H + me * n2 + c * cols, vec_width=cols,
                                                dtype=fx.Float32, mask=routed[s]))
                y = [v[j] * rstd[s] * fx.Float32(sc[j]) for j in range_constexpr(cols)]
                nb = _tp_unpack([Vec.from_elements([y[2 * j], y[2 * j + 1]], fx.Float32).to(fx.BFloat16)
                                 .bitcast(fx.Int32)[0] for j in range_constexpr(cols // 2)], cols // 2)
                for j in range_constexpr(cols):
                    t = nb[j] * weights[s]
                    acc[j] = t if s == 0 else acc[j] + t
            packed = [Vec.from_elements([acc[2 * j], acc[2 * j + 1]], fx.Float32).to(fx.BFloat16)
                      .bitcast(fx.Int32)[0] for j in range_constexpr(cols // 2)]
            if const_expr(shared):
                ts = fx.Float32(llvm.load(T.f32, _lds_ptr(base, TOPK * 4), alignment=4))
                rms = fx.math.sqrt(ts / fx.Float32(float(H)) + eps)
                shr = buffer_ops.create_buffer_resource(SHARED, max_size=False, num_records_bytes=m * n2 * 2)
                hv = _tp_unpack(Vec(buffer_ops.buffer_load(shr, (token * n2 + c * cols) // 2, vec_width=cols // 2,
                                                           dtype=fx.Int32)), cols // 2)
                ssr = buffer_ops.create_buffer_resource(SHSCALE, max_size=False, num_records_bytes=H * 4)
                hsc = Vec(buffer_ops.buffer_load(ssr, me * n2 + c * cols, vec_width=cols, dtype=fx.Float32))
                term = [hv[j] / rms * fx.Float32(hsc[j]) for j in range_constexpr(cols)]
                tb = _tp_unpack([Vec.from_elements([term[2 * j], term[2 * j + 1]], fx.Float32).to(fx.BFloat16)
                                 .bitcast(fx.Int32)[0] for j in range_constexpr(cols // 2)], cols // 2)
                ab = _tp_unpack(packed, cols // 2)
                tot2 = [ab[j] + tb[j] for j in range_constexpr(cols)]
                packed = [Vec.from_elements([tot2[2 * j], tot2[2 * j + 1]], fx.Float32).to(fx.BFloat16)
                          .bitcast(fx.Int32)[0] for j in range_constexpr(cols // 2)]
            word = Vec.from_elements(packed, fx.Int32)
            off = (token * H + me * n2 + c * cols) // 2
            for j in range_constexpr(peers):
                lr = buffer_ops.create_buffer_resource_from_addr(_raw(_sel(pools, (wid + j) % peers) + TP_LAND),
                                                                 num_records_bytes=m * H * 2)
                buffer_ops.buffer_store(word, lr, off, cache_modifier=SYS)
            fx.rocdl.s_waitcnt(vmcnt=0)
            fx.gpu.barrier()
            _signal_words(ctls, wid, fx.Int64(TP_LANDW) + fx.Int64(token) * 32 + fx.Int64(me * cs + part) * 4,
                          ep + 1)
            _await_words(ctl + TP_LANDW + fx.Int64(token) * 32, peers * cs, ep + 1, err, bail, ctl + TP_ERRW, peers)
            own = buffer_ops.create_buffer_resource_from_addr(_raw(pool + TP_LAND), num_records_bytes=m * H * 2)
            outr = buffer_ops.create_buffer_resource(OUT, max_size=False, num_records_bytes=m * H * 2)
            c0 = (wid % cs) * (H // cs) + tx * rcols
            for j in range_constexpr(rcols // 8):
                row = buffer_ops.buffer_load(own, (token * H + c0 + j * 8) // 2, vec_width=4, dtype=fx.Int32)
                buffer_ops.buffer_store(row, outr, (token * H + c0 + j * 8) // 2)
            fx.gpu.barrier()
            # the call's last combine workgroup bumps the epoch (every workgroup of the call read it before), raises
            # this rank's sticky error in every rank's control words, tagged with this call, once, and records an
            # error raised by an earlier call. A raise at the end of call c reaches every rank before the end of call
            # c + 1 (whose words each rank waits for come after it), so every rank records it at call c + 1.
            if _last_arriver(loc + fx.Int64(4 * LOC_RET), m * cs) == 1:
                _atomic_agent(llvm.AtomicBinOp.xchg, loc + fx.Int64(4 * LOC_EP), ep + 1)
                if (_load_sys(err) != 0) & (_load_sys(ctl + (TP_ERRW + fx.Int64(me) * 4)) == 0):
                    for j in range_constexpr(peers):
                        _store_sys(ctls[j] + (TP_ERRW + fx.Int64(me) * 4), ep + 1)
                    fx.rocdl.s_waitcnt(vmcnt=0)  # the raise lands before the next call's words
                raised = fx.Int32(0)
                for j in range_constexpr(peers):
                    w = _load_sys(ctl + (TP_ERRW + 4 * j))
                    raised = raised | ((w != 0) & (ep + 1 - w > 0)).select(fx.Int32(1), fx.Int32(0))
                if raised != 0:
                    _atomic_agent(llvm.AtomicBinOp.xchg, loc + fx.Int64(4 * LOC_PEER), 1)

    return tile, (TOPK + 1) * 4, cs


@functools.cache
@launcher
def compile_tp_fused(*, peers, bm=TP_BM, kw=4, pf1=3, ni=2, tn2=128, pf2=4, hot=True, shared=False):
    """A tensor-parallel rank's routed experts over the sort of ``compile_sort_tp`` in one launch: GEMM1 tiles on the
    rank's ``I / peers`` columns of every expert's W1 (intermediate pushed to every rank), GEMM2 tiles on its ``H /
    peers`` rows of W2 (square-sum partials pushed to every rank), then the combine (``_combine_tp_tile``): every rank
    ends with the whole rows in ``OUT``. Workgroups only wait for lower ids of their own rank and for other ranks'
    GEMM1 / GEMM2 tiles, which never wait for another rank, so the launch cannot deadlock while every rank runs it.
    Readiness is one word per (item, source rank) holding the call's epoch + 1 (``LOC`` keeps the epoch), so no word
    is reset and an aborted call leaves nothing behind; a wait past ``TP_DEADLINE``, or routing hashes that differ
    between ranks, set the sticky error in ``LOC`` (the other waits stop, later calls skip them; the host reads it),
    which the call's end raises to every rank (``LOC_PEER`` on every rank at the next call)."""
    icols, ocols = I // peers, H // peers
    g1, tn1, lds1 = _gemm1_tile(kw=kw, pf=pf1, bm=bm, ni=ni, nbuf=0, signal=True, ne=TP_E, icols=icols,
                                peers=peers)
    n_ready = I // tn1
    g2, lds2 = _gemm2_tile(tn=tn2, bm=bm, pf=pf2, nbuf=0, signal=n_ready, hot=hot, ne=TP_E, row_ssq=True,
                           ocols=ocols, peers=peers)
    cm, ldsc, cs = _combine_tp_tile(peers=peers, tn2=tn2, shared=shared)
    lds = max(lds1, lds2, ldsc)
    c1, c2 = icols // tn1, ocols // tn2
    n_cm = TP_MAX_TOKENS * cs
    name = (f"moe_tp{peers}_a8w4_relu2_norm_h8192_i4096_bm{bm}_g1_tn{tn1}_kw{kw}_pf{pf1}_g2_tn{tn2}_pf{pf2}"
            + ("_hot" if hot else "") + ("_shared" if shared else ""))

    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, lds, 16]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(A: fx.Tensor, AS: fx.Tensor, W13: fx.Tensor, WS13: fx.Tensor, W2: fx.Tensor, WS2: fx.Tensor,
               SLOTS: fx.Tensor, SHARED: fx.Tensor, SHSCALE: fx.Tensor, OUT: fx.Tensor, TID: fx.Tensor,
               TW: fx.Tensor, SCALE: fx.Tensor, IDS: fx.Tensor, WT: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor,
               LOC: fx.Tensor, m: fx.Int32, nmb: fx.Int32, eps_bits: fx.Int32, me: fx.Int32,
               p0: fx.Int64, p1: fx.Int64, p2: fx.Int64, p3: fx.Int64, p4: fx.Int64, p5: fx.Int64, p6: fx.Int64,
               p7: fx.Int64, q0: fx.Int64, q1: fx.Int64, q2: fx.Int64, q3: fx.Int64, q4: fx.Int64, q5: fx.Int64,
               q6: fx.Int64, q7: fx.Int64):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        base = fx.Int32(fx.ptrtoint(smem.raw.ptr))
        bid = fx.Int32(fx.block_idx.x)
        live = fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(fx.Int32(NV[0])))) // bm
        n1 = live * c1
        n2 = live * c2
        if bid < n1 + n2 + n_cm:
            # the call's epoch and the sticky error, as the previous call left them
            ep = fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(fx.Int32(LOC[LOC_EP]))))
            bail = fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(fx.Int32(LOC[LOC_ERR]))))
            peer = (me, [p0, p1, p2, p3, p4, p5, p6, p7][:peers], [q0, q1, q2, q3, q4, q5, q6, q7][:peers],
                    _tensor_addr(LOC), ep, bail)
            # workgroups by id: GEMM1 tiles, GEMM2 tiles, combine, then the unused ones (no waiting workgroup is
            # dispatched after them)
            if bid < n1:
                g1(base, bid, A, AS, W13, WS13, A, AS, IDS, EIDS, NV, m, TP_ROWS, nmb, fx.Int64(0), peer)
            else:
                if bid < n1 + n2:
                    g2(base, bid - n1, A, AS, W2, WS2, SLOTS, IDS, WT, EIDS, NV, m, TP_ROWS, nmb, fx.Int64(0),
                       fx.Int64(0), peer)
                else:
                    cm(base, bid - n1 - n2, TID, TW, SCALE, SLOTS, SHARED, SHSCALE, OUT, m,
                       eps_bits.bitcast(fx.Float32), live, peer)

    @flyc.jit
    def launch(A: fx.Tensor, AS: fx.Tensor, W13: fx.Tensor, WS13: fx.Tensor, W2: fx.Tensor, WS2: fx.Tensor,
               SLOTS: fx.Tensor, SHARED: fx.Tensor, SHSCALE: fx.Tensor, OUT: fx.Tensor, TID: fx.Tensor,
               TW: fx.Tensor, SCALE: fx.Tensor, IDS: fx.Tensor, WT: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor,
               LOC: fx.Tensor, m: fx.Int32, nmb: fx.Int32, eps_bits: fx.Int32, me: fx.Int32,
               p0: fx.Int64, p1: fx.Int64, p2: fx.Int64, p3: fx.Int64, p4: fx.Int64, p5: fx.Int64, p6: fx.Int64,
               p7: fx.Int64, q0: fx.Int64, q1: fx.Int64, q2: fx.Int64, q3: fx.Int64, q4: fx.Int64, q5: fx.Int64,
               q6: fx.Int64, q7: fx.Int64, stream: fx.Stream):
        kernel(A, AS, W13, WS13, W2, WS2, SLOTS, SHARED, SHSCALE, OUT, TID, TW, SCALE, IDS, WT, EIDS, NV, LOC, m,
               nmb, eps_bits, me, p0, p1, p2, p3, p4, p5, p6, p7, q0, q1, q2, q3, q4, q5, q6, q7).launch(
            grid=(nmb * (c1 + c2) + n_cm, 1, 1), block=(THREADS, 1, 1), stream=stream)

    launch.kernel_name = name
    return launch


@functools.cache
@launcher
def compile_sort_tp(*, max_tokens, peers, block_m=TP_BM, shared=False):
    """Workgroup 0: the routes of at most ``max_tokens`` (<= 64) tokens over all 256 experts sorted into blocks of
    ``block_m`` rows, deterministically (the same rows on every rank and in every call with the same ids): an
    expert's rows in token order, a route's rank in its expert = the popcount of the expert's token mask below its
    token (masks built by LDS atomic OR, which is order-free). Outputs as ``compile_sort``: ``ids[row] = token | slot
    << 24`` (padding: token ``n_tok``), ``w[row]``, ``eids[block]``, ``nv[0]``; and a hash of the routes into every
    rank's ``TP_HASH`` word of this rank (``ctls``), retired before the launch ends. ``shared``: workgroups 1 .. n_tok
    store the square sum of their token's row of the rank's shared-expert columns ``SHARED [n_tok, H / peers]`` into
    every rank's ``TP_SHSSQ`` (``peer``: the pools), retired before the launch ends."""
    assert block_m in (16, 32, 64) and max_tokens <= 64
    pairs = max_tokens * TOPK
    ppt = (pairs + THREADS - 1) // THREADS
    nb = max_blocks(max_tokens, block_m, TP_E)
    ms = nb * block_m
    shift = block_m.bit_length() - 1
    n2 = H // peers
    hcols = n2 // THREADS
    assert hcols in (2, 4, 8)
    name = f"moe_sort_tp{peers}_e256_top8_bm{block_m}_t{max_tokens}" + ("_shared" if shared else "")

    @fx.struct
    class Shared:
        mask: fx.Array[fx.Int32, 2 * TP_E]
        start: fx.Array[fx.Int32, TP_E]
        wsum: fx.Array[fx.Int32, 8]
        hsum: fx.Array[fx.Int32, 8]
        nvs: fx.Array[fx.Int32, 4]
        ids: fx.Array[fx.Int32, ms + 1]
        wts: fx.Array[fx.Int32, ms + 1]
        blk: fx.Array[fx.Int32, nb + 1]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(TID: fx.Tensor, TW: fx.Tensor, IDS: fx.Tensor, WT: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor,
               SHARED: fx.Tensor, n_tok: fx.Int32, me: fx.Int32,
               p0: fx.Int64, p1: fx.Int64, p2: fx.Int64, p3: fx.Int64, p4: fx.Int64, p5: fx.Int64, p6: fx.Int64,
               p7: fx.Int64, q0: fx.Int64, q1: fx.Int64, q2: fx.Int64, q3: fx.Int64, q4: fx.Int64, q5: fx.Int64,
               q6: fx.Int64, q7: fx.Int64):
        pools = [p0, p1, p2, p3, p4, p5, p6, p7][:peers]
        ctls = [q0, q1, q2, q3, q4, q5, q6, q7][:peers]
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx = fx.thread_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        bid = fx.Int32(fx.block_idx.x)
        if bid == 0:
            mask, start, ids, wts, blk = smem.mask.ptr, smem.start.ptr, smem.ids.ptr, smem.wts.ptr, smem.blk.ptr
            n_pairs = n_tok * TOPK
            ids_r = buffer_ops.create_buffer_resource(IDS, max_size=False, num_records_bytes=ms * 4)
            w_r = buffer_ops.create_buffer_resource(WT, max_size=False, num_records_bytes=ms * 4)
            e_r = buffer_ops.create_buffer_resource(EIDS, max_size=False, num_records_bytes=nb * 4)
            pr = []
            hsh = fx.Int32(0)  # order-free hash of the routes: a sum of per-route mixes
            for k in range_constexpr(ppt):
                p = tx + k * THREADS
                pc = (p < n_pairs).select(p, n_pairs - 1)
                e_p = fx.Int32(TID[pc])
                valid = (p < n_pairs) & (e_p >= 0) & (e_p < TP_E)
                pr.append((p, valid, valid.select(e_p, fx.Int32(0)), fx.Float32(TW[pc])))
                mix = (e_p + 0x3C6EF372) * fx.Int32(-1640531535) + p * fx.Int32(-2048144777)
                hsh = hsh + (p < n_pairs).select(mix ^ (mix.shrui(fx.Int32(15))), fx.Int32(0))
            hsh = hsh + _wave_sum_i32(hsh)
            for j in range_constexpr((ms + 1 + THREADS - 1) // THREADS):
                r = tx + j * THREADS
                if r < ms + 1:
                    ids[r] = n_tok
                    wts[r] = 0
            for j in range_constexpr(2 * TP_E // THREADS):
                mask[tx + j * THREADS] = 0
            fx.gpu.barrier()
            for p, valid, e, _w in pr:
                t = p // TOPK
                if valid:
                    _lds_atomic_or_i32(mask + (2 * e + (t >> 5)), fx.Int32(1) << (t & 31))
            fx.gpu.barrier()
            # thread tx owns expert tx: padded count, then the block-padded scan over the 256 experts
            e_t = tx
            lo, hi = fx.Int32(mask[2 * e_t]), fx.Int32(mask[2 * e_t + 1])
            cnt = _popc(lo) + _popc(hi)
            padded = (cnt + (block_m - 1)) & ~(block_m - 1)
            incl = _wave_incl_scan(padded)
            if lane == 63:
                smem.wsum.ptr[wave] = incl
            fx.gpu.barrier()
            prior = fx.Int32(0)
            for w in range_constexpr(THREADS // 64):
                prior = prior + (wave > w).select(fx.Int32(smem.wsum.ptr[w]), fx.Int32(0))
            st = prior + incl - padded
            start[e_t] = st
            if tx == THREADS - 1:
                NV[0] = prior + incl
                smem.nvs.ptr[0] = prior + incl
            for j in range_constexpr(max_tokens // block_m + 1):
                if j * block_m < padded:
                    blk[(st >> shift) + j] = e_t
            fx.gpu.barrier()
            for p, valid, e, w in pr:
                t = p // TOPK
                m_lo, m_hi = fx.Int32(mask[2 * e]), fx.Int32(mask[2 * e + 1])
                below_lo = (t >= 32).select(m_lo, m_lo & ((fx.Int32(1) << (t & 31)) - 1))
                below_hi = (t >= 32).select(m_hi & ((fx.Int32(1) << (t & 31)) - 1), fx.Int32(0))
                rank = _popc(below_lo) + _popc(below_hi)
                r = valid.select(fx.Int32(start[e]) + rank, fx.Int32(ms))
                ids[r] = (t & 0x00FFFFFF) | ((p % TOPK) << 24)
                wts[r] = w.bitcast(fx.Int32)
            if lane == 0:
                smem.hsum.ptr[wave] = hsh
            fx.gpu.barrier()
            if tx == 0:
                h = fx.Int32(smem.hsum.ptr[0])
                for w in range_constexpr(1, THREADS // 64):
                    h = h + fx.Int32(smem.hsum.ptr[w])
                for j in range_constexpr(peers):
                    _store_sys(ctls[j] + TP_HASH + fx.Int64(me) * 4, h)
                fx.rocdl.s_waitcnt(vmcnt=0)
            nv = fx.Int32(smem.nvs.ptr[0])
            for j in range_constexpr((ms + THREADS - 1) // THREADS):
                r = tx + j * THREADS
                buffer_ops.buffer_store(fx.Int32(ids[r]), ids_r, r, mask=r < nv)
                buffer_ops.buffer_store(fx.Int32(wts[r]), w_r, r, mask=r < nv)
            for j in range_constexpr((nb + THREADS - 1) // THREADS):
                b = tx + j * THREADS
                buffer_ops.buffer_store(fx.Int32(blk[b]), e_r, b, mask=b < (nv >> shift))
        else:
            if const_expr(shared):
                t = bid - 1
                shr = buffer_ops.create_buffer_resource(SHARED, max_size=False, num_records_bytes=n_tok * n2 * 2)
                raw = Vec(buffer_ops.buffer_load(shr, (t * n2 + tx * hcols) // 2, vec_width=hcols // 2,
                                                 dtype=fx.Int32))
                vals = _tp_unpack(raw, hcols // 2)
                sq = fx.Float32(0.0)
                for v in vals:
                    sq = fx.math.fma(v, v, sq)
                for sh in range_constexpr(6):
                    sq = sq + sq.shuffle_xor(1 << sh, 64)
                if lane == 0:
                    smem.wsum.ptr[wave] = sq.bitcast(fx.Int32)
                fx.gpu.barrier()
                if tx == 0:
                    tot = fx.Int32(smem.wsum.ptr[0]).bitcast(fx.Float32)
                    for w in range_constexpr(1, THREADS // 64):
                        tot = tot + fx.Int32(smem.wsum.ptr[w]).bitcast(fx.Float32)
                    for j in range_constexpr(peers):
                        hr = buffer_ops.create_buffer_resource_from_addr(
                            _raw(_sel(pools, (bid + j) % peers) + TP_SHSSQ), num_records_bytes=TP_MAX_TOKENS * 8 * 4)
                        buffer_ops.buffer_store(tot, hr, t * 8 + me, cache_modifier=SYS)
                    fx.rocdl.s_waitcnt(vmcnt=0)

    @flyc.jit
    def launch_sort(TID: fx.Tensor, TW: fx.Tensor, IDS: fx.Tensor, WT: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor,
                    SHARED: fx.Tensor, n_tok: fx.Int32, me: fx.Int32,
                    p0: fx.Int64, p1: fx.Int64, p2: fx.Int64, p3: fx.Int64, p4: fx.Int64, p5: fx.Int64,
                    p6: fx.Int64, p7: fx.Int64, q0: fx.Int64, q1: fx.Int64, q2: fx.Int64, q3: fx.Int64, q4: fx.Int64,
                    q5: fx.Int64, q6: fx.Int64, q7: fx.Int64, stream: fx.Stream):
        kernel(TID, TW, IDS, WT, EIDS, NV, SHARED, n_tok, me, p0, p1, p2, p3, p4, p5, p6, p7, q0, q1, q2, q3, q4, q5,
               q6, q7).launch(
            grid=((1 + n_tok) if shared else 1, 1, 1), block=(THREADS, 1, 1), stream=stream)

    launch_sort.kernel_name = name
    return launch_sort
