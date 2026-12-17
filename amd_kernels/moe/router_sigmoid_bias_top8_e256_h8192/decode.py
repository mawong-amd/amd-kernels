# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Decode routing launch (up to ``MAX_M`` rows): gate GEMM, top-8, the local experts' sort and the MXFP8 rows in one
launch of 64-256 workgroups.

GEMM: workgroup (tile, K slice, row split) owns 64 experts x ``NBK`` 64-K blocks x its rows; wave w takes the 16
experts of fragment 4 tile + w (shuffled gate: one contiguous 1 KB load per fragment and 32-K step, all issued at once),
the rows go HBM / L2 -> LDS by ``buffer_load ... lds`` (the swizzled fragments of ``prefill.py``). Each workgroup
stores its fp32 partials to slab [K slice, rows, 256] with the call's parity in each word's lowest mantissa bit (the
hand-off of ``router_sigmoid_bias_top16_e896_h7168``: a workgroup's epoch word advances once a call, so the previous
call's words, never an older one's, carry the other parity), every row of its fragments (rows past M repeat the last
row), so a call overwrites every word.

Top-8: token t is taken by wave t % 4 of the t // 4-th workgroup of tiles 0-2; lane l loads experts 4 l .. 4 l + 3 of
all K slices until every word carries the parity and sums them in slice order; 8 rounds of a DPP max over the lanes'
best order-preserving keys pick the slots (equal choices: the lowest lane, then the lowest j, so the lower id). Every
token slot of the row tier then publishes its 8 routes (id | parity << 31, weight; slots past M too, so a call rewrites
every published word).

Sort: workgroup ``SORT_WG`` loads the published routes until all carry the parity, counts them per (wave, 64-route
chunk, expert) by the 5 key-bit ballots of ``sort.py``, scans, and writes every route's row (route order, experts
padded to ``block_m``), the padding rows, the block experts and the valid row count. Without the sort (``sort=False``,
for callers that sort the top-8 themselves) the routes are not published and the launch ends with the top-8 and the
quant. Tile-3 workgroups quantize their rows' K slice from the LDS tile after their partials are stored.
"""
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ods
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from amd_kernels.common import buffer_ops
from amd_kernels.warm_up import launcher

from .prefill import _fp8_bf16, _pk_umax16, _umax, _e8m0, _lds_ptr, _raw, sigmoid
from .reference import E, H, NE, TOPK
from .sort import _ballot, _below, _popc, _wave_incl_scan

NB = H // 64
MAX_GRID = 256
MAX_M = 448
SC1 = 0x10  # agent-scope (cross-XCD) stores and loads of the hand-off
FLAG_WORDS = MAX_GRID  # one epoch word per workgroup
KEY_BITS = (NE - 1).bit_length()
SORT_WG = 3  # tile 3, K slice 0, row split 0: present in every grid
# row fragments -> (K slices, row splits); 4 column tiles x K slices x row splits workgroups; measured, graph replay over
# cold gates (sweep in the benchmark directory)
CONFIG = {mt: (16, 1) if mt == 1 else (16, 2) if mt == 2 else (8, 8) if mt == 14 else (16, 4)
          for mt in range(1, MAX_M // 16 + 1)}
DPP_TREE = (0xB1, 0x4E, 0x141, 0x140, 0x142, 0x143)


def config(mt: int, split: tuple | None = None):
    ks, ms = split or CONFIG[mt]
    mtp = -(-mt // ms)
    return ks, ms, mtp, NB // ks


def slab_rows(mt: int, split: tuple | None = None) -> int:
    ks, ms, mtp, _ = config(mt, split)
    return ms * mtp * 16


def partial_bytes(mt: int, split: tuple | None = None) -> int:
    """The slabs, then the published routes (id | parity << 31, weight) of the largest call."""
    return config(mt, split)[0] * slab_rows(mt, split) * E * 4 + MAX_M * TOPK * 8


def grid(mt: int, split: tuple | None = None) -> int:
    ks, ms, _, _ = config(mt, split)
    return 4 * ks * ms


def _dpp(v, ctrl):
    """DPP move; a lane without a source reads 0 (the identity of the unsigned max)."""
    return fx.Uint32(_rocdl_ods.update_dpp(T.i32, _raw(fx.Int32(0)), _raw(fx.Int32(v)), ctrl, 0xF, 0xF, True))


def _key(f):
    """Order-preserving unsigned key of an fp32 (0 below every finite value's key)."""
    b = f.bitcast(fx.Int32)
    return fx.Uint32(b ^ ((b >> 31) | fx.Int32(-(2**31))))


def _barrier():
    llvm.inline_asm(None, [], "s_barrier", "~{memory}", has_side_effects=True)


def _readlane(v, lane):
    return fx.Int32(fx.rocdl.readlane(T.i32, fx.Int32(v), fx.Int32(lane)))


def _same_mask(k, r, routes):
    """(route, key, local, the wave's lanes with this lane's local expert) of one 64-route chunk: the AND of the 5
    key-bit ballots or their complements."""
    loc = (r < routes) & (k >= 0) & (k < NE)
    same = _ballot(loc)
    for bit in range(KEY_BITS):
        bb = _ballot(((k >> bit) & 1) != 0)
        same = same & (((k >> bit) & 1) != 0).select(bb, ~bb)
    return r, k, loc, same


@functools.cache
@launcher
def compile_route_decode(mt: int, block_m: int, skel: int = 0, split: tuple | None = None, sort: bool = True):
    """The whole decode routing of ``16 (mt - 1) < M <= 16 mt`` rows (``sort``: with the local experts' sort in
    ``block_m``-row blocks); ``skel`` (floors, outputs meaningless) 1: no sort or quant, 3: no consumers either, 8: no
    quant, 16: no sort."""
    KS, MS, MTP, NBK = config(mt, split)
    SR = slab_rows(mt, split)
    G = grid(mt, split)
    shift = block_m.bit_length() - 1
    LDS_X = NBK * MTP * 2048
    XD = 2 * MTP  # activation DMAs per block
    XPW = -(-XD // 4)
    CPW = -(-(mt * 16 * TOPK // 64) // 4)  # 64-route chunks a wave sorts
    TAB = 4 * CPW * (NE + 1)

    @fx.struct
    class Shared:
        buf: fx.Array[fx.Uint8, LDS_X, 16]
        bias: fx.Array[fx.Float32, E, 16]
        tab: fx.Array[fx.Int32, TAB, 16]
        first: fx.Array[fx.Int32, NE + 1, 16]
        count: fx.Array[fx.Int32, NE + 1, 16]
        bend: fx.Array[fx.Int32, NE + 1, 16]
        misc: fx.Array[fx.Int32, 4, 16]

    name = (f"moe_route_decode_e{E}_h{H}_top{TOPK}_mt{mt}" + (f"_bm{block_m}" if sort else "_nosort")
            + f"_ks{KS}_ms{MS}" + (f"_skel{skel}" if skel else ""))

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def kernel(arg_x: fx.Int64, arg_w: fx.Int64, arg_bias: fx.Int64, arg_part: fx.Int64, arg_flags: fx.Int64,
               arg_xq: fx.Int64, arg_xs: fx.Int64, arg_tw: fx.Int64, arg_tid: fx.Int64, arg_sid: fx.Int64,
               arg_swt: fx.Int64, arg_eid: fx.Int64, arg_nv: fx.Int64, i32_m: fx.Int32, i32_eoff: fx.Int32,
               i32_scale: fx.Int32, i32_rows: fx.Int32):
        tx = fx.thread_idx.x
        bid = fx.Int32(fx.block_idx.x)
        smem = fx.SharedAllocator().allocate(Shared).peek()
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        g = lane // 16
        l16 = lane % 16
        r8 = lane // 8
        tile = bid % 4
        kz = (bid // 4) % KS
        msp = bid // (4 * KS)
        row0 = msp * (MTP * 16)
        lds_base = fx.Int32(fx.ptrtoint(smem.buf.ptr))

        flags = buffer_ops.create_buffer_resource_from_addr(arg_flags, num_records_bytes=FLAG_WORDS * 4)
        tag = fx.Int32(buffer_ops.buffer_load(flags, bid, vec_width=1, dtype=fx.Int32, cache_modifier=SC1 | 1)) + 1

        xr = buffer_ops.create_buffer_resource_from_addr(arg_x, num_records_bytes=i32_m * (H * 2))
        wr = buffer_ops.create_buffer_resource_from_addr(arg_w, num_records_bytes=E * H * 2)
        aux_x = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), 0)
        for b in range_constexpr(NBK):
            blk = kz * NBK + b
            for i in range_constexpr(XPW):
                d = wave + 4 * i
                dc = (d < XD).select(d, fx.Int32(XD - 1))  # spare DMAs repeat the last one
                row = row0 + (dc // 2) * 16 + (dc % 2) * 8 + r8
                row = (row < i32_m).select(row, i32_m - 1)
                src = row * (H * 2) + ((lane % 8) ^ ((r8 // 2) + (dc % 2) * 4)) * 16
                dd = fx.Int32(fx.rocdl.readfirstlane(T.i32, lds_base + (b * MTP) * 2048 + dc * 1024))
                lp = fx.to_llvm_ptr(fx.inttoptr(fx.PointerType.get(T.i8, fx.AddressSpace.Shared), fx.Int64(dd)))
                _rocdl_ods.raw_ptr_buffer_load_async_lds(
                    xr, lp, fx.Int32(16).ir_value(), fx.Int32(src).ir_value(),
                    fx.Int32(blk * 128).ir_value(), fx.Int32(0).ir_value(), aux=aux_x)
        ef = 4 * tile + wave
        wv = [[Vec(buffer_ops.buffer_load(wr, (((ef * (H // 32) + (kz * NBK + b) * 2 + kk) * 1024 + lane * 16) // 4),
                                          vec_width=4, dtype=fx.Int32, cache_modifier=2))
               for kk in range_constexpr(2)] for b in range_constexpr(NBK)]
        if tx < E:
            br = buffer_ops.create_buffer_resource_from_addr(arg_bias, num_records_bytes=E * 4)
            smem.bias.ptr[tx] = fx.Float32(buffer_ops.buffer_load(br, tx, vec_width=1, dtype=fx.Float32))
        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
        _barrier()

        r8r = l16 % 8
        hh = l16 // 8
        rd_off = [hh * 1024 + (r8r * 8 + ((kk * 4 + g) ^ ((r8r // 2) + hh * 4))) * 16 for kk in range_constexpr(2)]

        def rd(b, m, kk):
            return Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(lds_base + (b * MTP + m) * 2048 + rd_off[kk]),
                                 alignment=16))

        acc = [Vec.filled(4, 0.0, fx.Float32) for _ in range_constexpr(MTP)]
        for b in range_constexpr(NBK):
            for kk in range_constexpr(2):
                a = wv[b][kk].bitcast(fx.BFloat16)
                for m in range_constexpr(MTP):
                    acc[m] = Vec(fx.rocdl.mfma_f32_16x16x32_bf16(
                        Vec.make_type(4, fx.Float32), [a, rd(b, m, kk).bitcast(fx.BFloat16), acc[m], 0, 0, 0]))
        pr = buffer_ops.create_buffer_resource_from_addr(arg_part, num_records_bytes=KS * SR * (E * 4))
        pub = buffer_ops.create_buffer_resource_from_addr(arg_part + fx.Int64(KS * SR * E * 4),
                                                          num_records_bytes=MAX_M * TOPK * 8)
        for m in range_constexpr(MTP):
            row = row0 + m * 16 + l16
            v = acc[m].bitcast(fx.Int32)
            v = Vec.from_elements([(fx.Int32(v[e]) & fx.Int32(-2)) | (tag & 1) for e in range_constexpr(4)], fx.Int32)
            buffer_ops.buffer_store(v, pr, ((kz * SR + row) * E + ef * 16 + g * 4) * 4, offset_is_bytes=True,
                                    cache_modifier=SC1)
        buffer_ops.buffer_store(tag, flags, bid, mask=tx == 0, cache_modifier=SC1)

        if tile == 3:
            if const_expr(not skel & 9):
                xqr = buffer_ops.create_buffer_resource_from_addr(arg_xq, num_records_bytes=i32_m * H)
                xsr = buffer_ops.create_buffer_resource_from_addr(arg_xs, num_records_bytes=i32_m * (H // 32))
                for m in range_constexpr(MTP):
                    if m % 4 == wave:
                        qrow = row0 + m * 16 + l16
                        qok = qrow < i32_m
                        for b in range_constexpr(NBK):
                            blk = kz * NBK + b
                            es = []
                            for kk in range_constexpr(2):
                                xw = rd(b, m, kk)
                                mags = [fx.Int32(xw[j]) & fx.Int32(0x7FFF7FFF) for j in range_constexpr(4)]
                                mx = _pk_umax16(_pk_umax16(mags[0], mags[1]), _pk_umax16(mags[2], mags[3]))
                                mx = _umax(mx & 0xFFFF, (mx >> 16) & 0xFFFF)
                                for sh in (16, 32):
                                    mx = _umax(mx, mx.shuffle_xor(sh, 64))
                                e = _e8m0((mx << 16).bitcast(fx.Float32))
                                scale = (e << 23).bitcast(fx.Float32)
                                lo = _fp8_bf16(_fp8_bf16(fx.Int32(0), xw[0], scale, False), xw[1], scale, True)
                                hi = _fp8_bf16(_fp8_bf16(fx.Int32(0), xw[2], scale, False), xw[3], scale, True)
                                buffer_ops.buffer_store(Vec.from_elements([lo, hi], fx.Int32), xqr,
                                                        qrow * H + blk * 64 + kk * 32 + g * 8, offset_is_bytes=True,
                                                        mask=qok)
                                es.append(e)
                            buffer_ops.buffer_store((es[0] | (es[1] << 8)).to(fx.Int16), xsr, qrow * (H // 32) + blk * 2,
                                                    offset_is_bytes=True, mask=qok & (g == 0))
        else:
            # every token slot of the config publishes (so a call rewrites every word the sort may poll); only the
            # first M write the outputs
            c = (bid // 4) * 3 + tile
            if (c < 4 * mt) & (skel & 2 == 0):
                tok = c * 4 + wave
                live = tok < i32_m
                tokc = tok
                stale = fx.Int32(1)
                qacc = Vec.filled(4, 0.0, fx.Float32)
                while stale != 0:
                    parts = [Vec(buffer_ops.buffer_load(pr, ((s * SR + tokc) * E + 4 * lane), vec_width=4, dtype=fx.Int32,
                                                        cache_modifier=SC1 | 1)) for s in range_constexpr(KS)]
                    bad = fx.Int32(0)
                    tot = None
                    for s in range_constexpr(KS):
                        for e in range_constexpr(4):
                            bad = bad | (fx.Int32(parts[s][e]) ^ tag)
                        pw = Vec.from_elements([fx.Int32(parts[s][e]) & fx.Int32(-2) for e in range_constexpr(4)],
                                               fx.Int32).bitcast(fx.Float32)
                        tot = pw if tot is None else tot + pw
                    qacc = tot
                    stale = _popc(_ballot((bad & 1) != 0))
                    fx.rocdl.s_sleep(1)
                bv = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(fx.Int32(fx.ptrtoint(smem.bias.ptr)) + lane * 16),
                                   alignment=16))
                sg = [sigmoid(fx.Float32(qacc[j])) for j in range_constexpr(4)]
                key = [_key(sg[j] + fx.Float32(bv[j])) for j in range_constexpr(4)]
                sel_id, sel_s = [], []
                for k in range_constexpr(TOPK):
                    # the lane's best (lowest j among equals), the wave max by a DPP tree (lane 63), the lowest lane
                    # holding it
                    best = key[0]
                    bj = fx.Int32(0)
                    for j in range_constexpr(1, 4):
                        up = key[j] > best
                        best = up.select(key[j], best)
                        bj = up.select(fx.Int32(j), bj)
                    mx = best
                    for ctrl in DPP_TREE:
                        r = _dpp(mx, ctrl)
                        mx = (r > mx).select(r, mx)
                    mx = fx.Uint32(_readlane(mx, 63))
                    first = fx.Int32(fx.math.cttz(_ballot(best == mx)).to(fx.Int32))
                    wj = _readlane(bj, first)
                    sel_id.append(first * 4 + wj)
                    sj = sg[0]
                    for j in range_constexpr(1, 4):
                        sj = (wj == j).select(sg[j], sj)
                    sel_s.append(fx.Int32(_readlane(sj.bitcast(fx.Int32), first)).bitcast(fx.Float32))
                    for j in range_constexpr(4):
                        key[j] = ((lane == first) & (wj == j)).select(fx.Uint32(0), key[j])
                total = sel_s[0]
                for k in range_constexpr(1, TOPK):
                    total = total + sel_s[k]
                mul = i32_scale.bitcast(fx.Float32) / total
                ow = sel_s[0] * mul
                oi = sel_id[0]
                for k in range_constexpr(1, TOPK):
                    ow = (lane == k).select(sel_s[k] * mul, ow)
                    oi = (lane == k).select(sel_id[k], oi)
                ob = i32_m * (TOPK * 4)
                twr = buffer_ops.create_buffer_resource_from_addr(arg_tw, num_records_bytes=ob)
                tir = buffer_ops.create_buffer_resource_from_addr(arg_tid, num_records_bytes=ob)
                keep = live & (lane < TOPK)
                buffer_ops.buffer_store(ow, twr, tokc * TOPK + lane, mask=keep)
                buffer_ops.buffer_store(oi, tir, tokc * TOPK + lane, mask=keep)
                if const_expr(sort and not skel & 1):
                    # the route published for the sort workgroup, the call's parity in the id word's bit 31
                    buffer_ops.buffer_store(Vec.from_elements([oi | ((tag & 1) << 31), ow.bitcast(fx.Int32)], fx.Int32),
                                            pub, (tokc * TOPK + lane) * 8, offset_is_bytes=True, mask=lane < TOPK,
                                            cache_modifier=SC1)
        if const_expr(sort and not skel & 17):
            if bid == SORT_WG:
                # every route of the call (polled until each carries the parity), in route order, padded to block_m
                routes = i32_m * TOPK
                par = tag & 1
                sid = buffer_ops.create_buffer_resource_from_addr(arg_sid, num_records_bytes=i32_rows * 4)
                swt = buffer_ops.create_buffer_resource_from_addr(arg_swt, num_records_bytes=i32_rows * 4)
                rk = [fx.Int32(0)] * CPW
                rw = [fx.Int32(0)] * CPW
                stale = fx.Int32(1)
                while stale != 0:
                    bad = fx.Int32(0)
                    nk, nw = [], []
                    for c in range_constexpr(CPW):
                        r = (wave * CPW + c) * 64 + lane
                        inside = r < routes
                        v = Vec(buffer_ops.buffer_load(pub, r * 2, vec_width=2, dtype=fx.Int32, mask=inside,
                                                       cache_modifier=SC1 | 1))
                        idw = fx.Int32(v[0])
                        bad = bad | inside.select(((idw >> 31) & 1) ^ par, fx.Int32(0))
                        nk.append((idw & 0x7FFFFFFF) - i32_eoff)
                        nw.append(fx.Int32(v[1]))
                    rk = nk
                    rw = nw
                    stale = _popc(_ballot(bad != 0))
                    fx.rocdl.s_sleep(1)
                # per (wave, chunk, expert) route counts, an exclusive scan over (wave, chunk) per expert, then each
                # route's row = expert start + routes of the expert in earlier chunks + earlier lanes of its chunk
                tab = smem.tab.ptr
                for j in range_constexpr(-(-TAB // 256)):
                    if tx + 256 * j < TAB:
                        tab[tx + 256 * j] = 0
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                _barrier()
                sm = []
                for c in range_constexpr(CPW):
                    r, k, loc, same = _same_mask(rk[c], (wave * CPW + c) * 64 + lane, routes)
                    sm.append((r, k, loc, same))
                    last = _popc(same) - 1 == _below(same, fx.Int32(0))
                    tab[(wave * CPW + c) * (NE + 1) + (loc & last).select(k, fx.Int32(NE))] = _popc(same)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                _barrier()
                if wave == 0:
                    le = lane % NE
                    run = fx.Int32(0)
                    for j in range_constexpr(4 * CPW):
                        v = fx.Int32(tab[j * (NE + 1) + le])
                        if lane < NE:
                            tab[j * (NE + 1) + le] = run
                        run = run + v
                    ct = (lane < NE).select(run, fx.Int32(0))
                    padded = (ct + (block_m - 1)) & ~(block_m - 1)
                    end = _wave_incl_scan(padded)
                    if lane < NE:
                        smem.first.ptr[le] = end - padded
                        smem.count.ptr[le] = ct
                        smem.bend.ptr[le] = end >> shift
                    if lane == 63:
                        smem.misc.ptr[1] = end
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                _barrier()
                for c in range_constexpr(CPW):
                    r, k, loc, same = sm[c]
                    ks = loc.select(k, fx.Int32(0))
                    row = _below(same, fx.Int32(smem.first.ptr[ks]) + fx.Int32(tab[(wave * CPW + c) * (NE + 1) + ks]))
                    tok = r // TOPK
                    buffer_ops.buffer_store(tok | ((r - tok * TOPK) << 24), sid, row, mask=loc)
                    buffer_ops.buffer_store(rw[c], swt, row, mask=loc)
                nv = fx.Int32(smem.misc.ptr[1])
                q = tx // 8
                lo = fx.Int32(smem.first.ptr[q % NE]) + fx.Int32(smem.count.ptr[q % NE])
                hi = fx.Int32(smem.bend.ptr[q % NE]) << shift
                pp = lo + tx % 8
                while pp < hi:
                    buffer_ops.buffer_store(i32_m, sid, pp)
                    buffer_ops.buffer_store(fx.Int32(0), swt, pp)
                    pp = pp + 8
                er = buffer_ops.create_buffer_resource_from_addr(arg_eid, num_records_bytes=(i32_rows >> shift) * 4)
                bends = [fx.Int32(smem.bend.ptr[k]) for k in range_constexpr(NE)]
                bb = tx
                while bb < (nv >> shift):
                    cntb = fx.Int32(0)
                    for k in range_constexpr(NE):
                        cntb = cntb + (bends[k] <= bb).select(fx.Int32(1), fx.Int32(0))
                    buffer_ops.buffer_store(cntb, er, bb)
                    bb = bb + 256
                nr = buffer_ops.create_buffer_resource_from_addr(arg_nv, num_records_bytes=4)
                buffer_ops.buffer_store(nv, nr, 0, mask=tx == 0)

    @flyc.jit
    def launch(arg_x: fx.Int64, arg_w: fx.Int64, arg_bias: fx.Int64, arg_part: fx.Int64, arg_flags: fx.Int64,
               arg_xq: fx.Int64, arg_xs: fx.Int64, arg_tw: fx.Int64, arg_tid: fx.Int64, arg_sid: fx.Int64,
               arg_swt: fx.Int64, arg_eid: fx.Int64, arg_nv: fx.Int64, i32_m: fx.Int32, i32_eoff: fx.Int32,
               i32_scale: fx.Int32, i32_rows: fx.Int32, stream: fx.Stream):
        kernel(arg_x, arg_w, arg_bias, arg_part, arg_flags, arg_xq, arg_xs, arg_tw, arg_tid, arg_sid, arg_swt, arg_eid,
               arg_nv, i32_m, i32_eoff, i32_scale, i32_rows).launch(grid=(G, 1, 1), block=(256, 1, 1), stream=stream)

    return launch
