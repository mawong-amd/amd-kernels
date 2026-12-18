# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Prefill-size launches: the routing sort over many workgroups with the MXFP8 quant of the bf16 rows in its first
launch, GEMM1 and GEMM2 (``kernel``'s tiles) in one launch with GEMM2 writing sorted rows and per-tile square sums,
and the normalizing combine that reads each routed row once.

Sort. ``compile_route_count``: workgroup ``c`` counts the local routes of tokens ``[128 c, 128 c + 128)`` per expert
into ``CNT[e, c]``; workgroups past the chunks quantize one bf16 row each. ``compile_route_place``: workgroup ``c``
sums the counts of every chunk (fixed order), scans the padded expert totals and places its chunk's routes at
``start[e] + routes of e in chunks < c + rank``; it pads the experts ``e`` with ``e % chunks == c`` and writes the block
experts of blocks ``c, c + chunks, ...``. The rank inside a chunk is an LDS atomic's arrival order: a route owns its
sorted row, so the order cannot change any bit of the result. ``POS[t, s]`` is the sorted row of route ``(t, s)`` or -1.

Combine. Route ``(t, s)``'s row ``y`` is ``bf16(y * rsq(ssq / 8192 + eps) * scale[e])`` with ``ssq`` the sum of the
GEMM2 tiles' square sums for prefill or the decode reduction over the bf16 row. The 8 slots are weighted and summed
in slot order in fp32 (one rounding).
"""
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from amd_kernels.common import buffer_ops
from amd_kernels.warm_up import launcher

from .kernel import (E, H, I, NE_MAX, THREADS, TOPK, _gemm1_tile, _gemm2_tile, _lds_atomic_add_i32, _quant_tile, _raw,
                     _tensor_addr, _wave_incl_scan)

CHUNK = 128  # tokens per routing workgroup
MAX_TOKENS = 32768
MAX_CHUNKS = MAX_TOKENS // CHUNK
PPT = CHUNK * TOPK // THREADS  # routes per thread


@functools.cache
@launcher
def compile_route_count(*, ne=E, quant=True):
    assert ne <= NE_MAX

    @fx.struct
    class Shared:
        count: fx.Array[fx.Int32, NE_MAX + 1]

    name = f"moe_route_count_e{ne}_top8" + ("_quant_mxfp8_h8192" if quant else "")

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(TID: fx.Tensor, CNT: fx.Tensor, X: fx.Tensor, XQ: fx.Tensor, XS: fx.Tensor, n_tok: fx.Int32,
               e_off: fx.Int32):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx = fx.thread_idx.x
        bid = fx.Int32(fx.block_idx.x)
        nch = (n_tok + (CHUNK - 1)) // CHUNK
        if bid < nch:
            count = smem.count.ptr
            n_pairs = n_tok * TOPK
            es = []
            for k in range_constexpr(PPT):
                p = bid * (CHUNK * TOPK) + tx + k * THREADS
                e_p = fx.Int32(TID[(p < n_pairs).select(p, n_pairs - 1)]) - e_off
                es.append(((p < n_pairs) & (e_p >= 0) & (e_p < ne)).select(e_p, fx.Int32(ne)))
            if tx < NE_MAX + 1:
                count[tx] = 0
            fx.gpu.barrier()
            for e_p in es:
                _lds_atomic_add_i32(count + e_p, 1)
            fx.gpu.barrier()
            cr = buffer_ops.create_buffer_resource(CNT, max_size=False, num_records_bytes=ne * MAX_CHUNKS * 4)
            buffer_ops.buffer_store(fx.Int32(count[tx % NE_MAX]), cr, (tx % NE_MAX) * MAX_CHUNKS + bid, mask=tx < ne)
        else:
            if const_expr(quant):
                _quant_tile(bid - nch, X, XQ, XS, n_tok)

    @flyc.jit
    def launch(TID: fx.Tensor, CNT: fx.Tensor, X: fx.Tensor, XQ: fx.Tensor, XS: fx.Tensor, n_tok: fx.Int32,
               e_off: fx.Int32, stream: fx.Stream):
        kernel(TID, CNT, X, XQ, XS, n_tok, e_off).launch(
            grid=((n_tok + (CHUNK - 1)) // CHUNK + (n_tok if quant else 0), 1, 1), block=(THREADS, 1, 1),
            stream=stream)
    launch.kernel_name = name
    return launch


@functools.cache
@launcher
def compile_route_place(*, block_m, ne=E):
    assert block_m in (16, 32, 64, 128) and ne <= NE_MAX
    parts = THREADS // 64
    per_part = MAX_CHUNKS // parts
    pad_rounds = (NE_MAX * block_m + THREADS - 1) // THREADS
    name = f"moe_route_place_e{ne}_top8_bm{block_m}"

    @fx.struct
    class Shared:
        count: fx.Array[fx.Int32, NE_MAX + 1]
        tot: fx.Array[fx.Int32, THREADS]
        bef: fx.Array[fx.Int32, THREADS]
        start: fx.Array[fx.Int32, 64]
        end: fx.Array[fx.Int32, 64]
        base: fx.Array[fx.Int32, 64]
        real: fx.Array[fx.Int32, 64]
        nvs: fx.Array[fx.Int32, 4]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(TID: fx.Tensor, TW: fx.Tensor, CNT: fx.Tensor, IDS: fx.Tensor, WT: fx.Tensor, EIDS: fx.Tensor,
               POS: fx.Tensor, NV: fx.Tensor, n_tok: fx.Int32, e_off: fx.Int32, rows: fx.Int32):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx = fx.thread_idx.x
        lane = tx % 64
        part = tx // 64
        c = fx.Int32(fx.block_idx.x)
        nch = (n_tok + (CHUNK - 1)) // CHUNK
        n_pairs = n_tok * TOPK
        count, tot, bef = smem.count.ptr, smem.tot.ptr, smem.bef.ptr
        start, end, basep, real = smem.start.ptr, smem.end.ptr, smem.base.ptr, smem.real.ptr
        cr = buffer_ops.create_buffer_resource(CNT, max_size=False, num_records_bytes=ne * MAX_CHUNKS * 4)
        prs = []
        for k in range_constexpr(PPT):
            p = c * (CHUNK * TOPK) + tx + k * THREADS
            pc = (p < n_pairs).select(p, n_pairs - 1)
            e_p = fx.Int32(TID[pc]) - e_off
            ok = (p < n_pairs) & (e_p >= 0) & (e_p < ne)
            prs.append((p, ok, ok.select(e_p, fx.Int32(ne)), fx.Float32(TW[pc])))
        t_sum = fx.Int32(0)
        b_sum = fx.Int32(0)
        for q in range_constexpr(per_part // 4):
            j0 = part * per_part + q * 4
            v = Vec(buffer_ops.buffer_load(cr, lane * MAX_CHUNKS + j0, vec_width=4, dtype=fx.Int32,
                                           mask=(lane < ne) & (j0 < nch)))
            for i in range_constexpr(4):
                val = (j0 + i < nch).select(fx.Int32(v[i]), fx.Int32(0))
                t_sum = t_sum + val
                b_sum = b_sum + (j0 + i < c).select(val, fx.Int32(0))
        tot[tx] = t_sum
        bef[tx] = b_sum
        if tx < NE_MAX + 1:
            count[tx] = 0
        fx.gpu.barrier()
        if part == 0:
            t_e = fx.Int32(tot[lane])
            b_e = fx.Int32(bef[lane])
            for q in range_constexpr(1, parts):
                t_e = t_e + fx.Int32(tot[q * 64 + lane])
                b_e = b_e + fx.Int32(bef[q * 64 + lane])
            t_e = (lane < ne).select(t_e, fx.Int32(0))
            padded = (t_e + (block_m - 1)) & ~(block_m - 1)
            e_end = _wave_incl_scan(padded)
            st = e_end - padded
            start[lane] = st
            end[lane] = e_end
            basep[lane] = st + b_e
            real[lane] = t_e
            if lane == 63:
                smem.nvs.ptr[0] = e_end
                if c == 0:
                    NV[0] = e_end
        fx.gpu.barrier()
        ids_r = buffer_ops.create_buffer_resource(IDS, max_size=False, num_records_bytes=rows * 4)
        wt_r = buffer_ops.create_buffer_resource(WT, max_size=False, num_records_bytes=rows * 4)
        pos_r = buffer_ops.create_buffer_resource(POS, max_size=False, num_records_bytes=n_pairs * 4)
        for p, ok, e_p, w in prs:
            rank = _lds_atomic_add_i32(count + e_p, 1)
            row = fx.Int32(basep[e_p % 64]) + rank
            buffer_ops.buffer_store(((p // TOPK) & 0x00FFFFFF) | ((p % TOPK) << 24), ids_r, row, mask=ok)
            buffer_ops.buffer_store(w, wt_r, row, mask=ok)
            buffer_ops.buffer_store(ok.select(row, fx.Int32(-1)), pos_r, p, mask=p < n_pairs)
        for q in range_constexpr(pad_rounds):
            idx = tx + q * THREADS
            e = idx // block_m
            r = idx % block_m
            ec = e % 64
            t_e = fx.Int32(real[ec])
            row = fx.Int32(start[ec]) + t_e + r
            mine = (e < ne) & (e % nch == c) & (row < fx.Int32(end[ec]))
            buffer_ops.buffer_store(n_tok, ids_r, row, mask=mine)
            buffer_ops.buffer_store(fx.Float32(0.0), wt_r, row, mask=mine)
        nv = fx.Int32(smem.nvs.ptr[0])
        b = c + nch * tx
        er = buffer_ops.create_buffer_resource(EIDS, max_size=False, num_records_bytes=(rows // block_m) * 4)
        first = b * block_m
        eid = fx.Int32(0)
        for e in range_constexpr(ne):
            eid = eid + (fx.Int32(end[e]) <= first).select(fx.Int32(1), fx.Int32(0))
        buffer_ops.buffer_store(eid, er, b, mask=first < nv)

    @flyc.jit
    def launch(TID: fx.Tensor, TW: fx.Tensor, CNT: fx.Tensor, IDS: fx.Tensor, WT: fx.Tensor, EIDS: fx.Tensor,
               POS: fx.Tensor, NV: fx.Tensor, n_tok: fx.Int32, e_off: fx.Int32, rows: fx.Int32, stream: fx.Stream):
        kernel(TID, TW, CNT, IDS, WT, EIDS, POS, NV, n_tok, e_off, rows).launch(
            grid=((n_tok + (CHUNK - 1)) // CHUNK, 1, 1), block=(THREADS, 1, 1), stream=stream)
    launch.kernel_name = name
    return launch


@functools.cache
@launcher
def compile_gemms_sorted(*, bm=64, pf1=3, ni=4, nb1=3, tn2=512, pf2=3, nb2=3, nwv=8, ne=E, afull=True, ks=1, wpe=0,
                         w2r=0):
    """GEMM1 and GEMM2 into the sorted rows in one launch: workgroups [0, N1) are GEMM1 tiles, the rest GEMM2 tiles,
    which wait at their block's ready counter (``kernel.compile_experts``'s protocol) so that they fill the CUs GEMM1's
    last tiles leave."""
    threads = 64 * nwv
    g1, tn1, lds1 = _gemm1_tile(kw=1, pf=pf1, bm=bm, ni=ni, nbuf=nb1, signal=True, nwv=nwv, ne=ne, hot=True, ks=ks,
                                afull=afull)
    g2, lds2 = _gemm2_tile(tn=tn2, bm=bm, pf=pf2, nbuf=nb2, signal=I // tn1, combine=False, hot=True, nwv=nwv, ne=ne,
                           sorted_out=True, w2r=w2r)
    lds = max(lds1, lds2)
    c1, c2 = I // tn1, H // tn2
    name = (f"moe_gemms_a8w4_relu2_sorted_ssq_h8192_i4096_bm{bm}_g1_tn{tn1}_pf{pf1}_r{nb1}"
            + (f"_ks{ks}" if ks != 1 else "") + ("_afull" if afull else "") + f"_g2_tn{tn2}_pf{pf2}_r{nb2}"
            + (f"_w{nwv}" if nwv != 4 else "") + (f"_wpe{wpe}" if wpe else "") + (f"_w2r{w2r}" if w2r else ""))

    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, lds, 16]

    @flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def kernel(A: fx.Tensor, AS: fx.Tensor, W1: fx.Tensor, WS1: fx.Tensor, Q: fx.Tensor, S: fx.Tensor, W2: fx.Tensor,
               WS2: fx.Tensor, Y: fx.Tensor, SSQ: fx.Tensor, IDS: fx.Tensor, WT: fx.Tensor, EIDS: fx.Tensor,
               NV: fx.Tensor, READY: fx.Tensor, m: fx.Int32, rows: fx.Int32, nmb: fx.Int32):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        base = fx.Int32(fx.ptrtoint(smem.raw.ptr))
        bid = fx.Int32(fx.block_idx.x)
        ready = _tensor_addr(READY)
        n1 = nmb * c1
        if bid < n1:
            g1(base, bid, A, AS, W1, WS1, Q, S, IDS, EIDS, NV, m, rows, nmb, ready)
        else:
            g2(base, bid - n1, Q, S, W2, WS2, Y, IDS, WT, EIDS, NV, m, rows, nmb, ready, _tensor_addr(SSQ))

    @flyc.jit
    def launch(A: fx.Tensor, AS: fx.Tensor, W1: fx.Tensor, WS1: fx.Tensor, Q: fx.Tensor, S: fx.Tensor, W2: fx.Tensor,
               WS2: fx.Tensor, Y: fx.Tensor, SSQ: fx.Tensor, IDS: fx.Tensor, WT: fx.Tensor, EIDS: fx.Tensor,
               NV: fx.Tensor, READY: fx.Tensor, m: fx.Int32, rows: fx.Int32, nmb: fx.Int32, stream: fx.Stream):
        kernel(A, AS, W1, WS1, Q, S, W2, WS2, Y, SSQ, IDS, WT, EIDS, NV, READY, m, rows, nmb).launch(
            grid=(nmb * (c1 + c2), 1, 1), block=(threads, 1, 1), stream=stream)
    launch.kernel_name = name
    if wpe:
        launch.compile_hints = {"waves_per_eu": wpe}
    return launch


@functools.cache
@launcher
def compile_combine_sorted(*, parts=16, ne=E, decode_tree=False):
    """Workgroup ``t`` combines token ``t`` from the sorted rows ``Y`` and the square sums ``SSQ`` (``parts`` per
    row): its routed slots are compacted in slot order into LDS and only those rows are read."""
    cols = 8
    passes = H // cols // THREADS
    assert parts * TOPK <= THREADS and parts & (parts - 1) == 0
    name = f"moe_combine_rmsnorm_sorted_h8192_top8_p{parts}" + ("_decode" if decode_tree else "")
    waves = THREADS // 64
    assert waves <= TOPK

    @fx.struct
    class Shared:
        rstd: fx.Array[fx.Float32, TOPK]
        wt: fx.Array[fx.Float32, TOPK]
        pos: fx.Array[fx.Int32, TOPK]
        exp: fx.Array[fx.Int32, TOPK]

    def unpack(raw):
        out = []
        for j in range_constexpr(cols // 2):
            dw = fx.Int32(raw[j])
            out += [(dw << 16).bitcast(fx.Float32), (dw & fx.Int32(-65536)).bitcast(fx.Float32)]
        return out

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(TID: fx.Tensor, TW: fx.Tensor, POS: fx.Tensor, SCALE: fx.Tensor, Y: fx.Tensor, SSQ: fx.Tensor,
               OUT: fx.Tensor, m: fx.Int32, rows: fx.Int32, eps_bits: fx.Int32, e_off: fx.Int32):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx = fx.thread_idx.x
        eps = eps_bits.bitcast(fx.Float32)
        qr = buffer_ops.create_buffer_resource(SSQ, max_size=False, num_records_bytes=rows * parts * 4)
        outr = buffer_ops.create_buffer_resource(OUT, max_size=False, num_records_bytes=m * H * 2)
        scr = buffer_ops.create_buffer_resource(SCALE, max_size=False, num_records_bytes=ne * H * 4)
        y_addr = _tensor_addr(Y)
        token = fx.Int32(fx.block_idx.x)
        oks = []
        for s in range_constexpr(TOPK):
            oks.append(fx.Int32(POS[token * TOPK + s]) >= 0)
        k = fx.Int32(0)
        dst = []
        for s in range_constexpr(TOPK):
            dst.append(k)
            k = k + oks[s].select(fx.Int32(1), fx.Int32(0))
        k = fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(k)))
        # square sums: thread (slot tx // parts, tile tx % parts), summed over the tiles by a fixed xor tree
        sl = (tx // parts) % TOPK
        r_me = fx.Int32(POS[token * TOPK + sl])
        ok_me = (r_me >= 0) & (tx < parts * TOPK)
        if const_expr(not decode_tree):
            sq = fx.Float32(buffer_ops.buffer_load(qr, ok_me.select(r_me, fx.Int32(0)) * parts + tx % parts,
                                                   vec_width=1, dtype=fx.Float32, mask=ok_me))
            for sh in range_constexpr(parts.bit_length() - 1):
                sq = sq + sq.shuffle_xor(1 << sh, 64)
        d_me = fx.Int32(0)
        for s in range_constexpr(TOPK):
            d_me = (sl == s).select(dst[s], d_me)
        if ok_me & (tx % parts == 0):
            if const_expr(not decode_tree):
                smem.rstd.ptr[d_me] = fx.Float32(fx.rocdl.rsq(T.f32, _raw(sq / fx.Float32(float(H)) + eps)))
            smem.wt.ptr[d_me] = fx.Float32(TW[token * TOPK + sl])
            smem.pos.ptr[d_me] = r_me
            smem.exp.ptr[d_me] = fx.Int32(TID[token * TOPK + sl]) - e_off
        fx.gpu.barrier()
        init = [_raw(fx.Float32(0.0).ir_value()) for _ in range(passes * cols)]
        for i, st in range(0, k, 1, init=init):
            ii = fx.Int32(i)
            w = fx.Float32(smem.wt.ptr[ii])
            row = fx.Int32(smem.pos.ptr[ii])
            e = fx.Int32(smem.exp.ptr[ii])
            yr = buffer_ops.create_buffer_resource_from_addr(_raw(y_addr + fx.Int64(row) * (H * 2)),
                                                             num_records_bytes=H * 2)
            raw = [Vec(buffer_ops.buffer_load(yr, (tx + p * THREADS) * cols // 2, vec_width=4, dtype=fx.Int32))
                   for p in range_constexpr(passes)]
            if const_expr(decode_tree):
                # Match kernel._combine_tile exactly. Tile sums round in a different order.
                sq = fx.Float32(0.0)
                for p in range_constexpr(passes):
                    for x in unpack(raw[p]):
                        sq = fx.math.fma(x, x, sq)
                for sh in range_constexpr(6):
                    sq = sq + sq.shuffle_xor(1 << sh, 64)
                if tx % 64 == 0:
                    smem.rstd.ptr[tx // 64] = sq
                fx.gpu.barrier()
                total = fx.Float32(smem.rstd.ptr[0])
                for wave in range_constexpr(1, waves):
                    total = total + fx.Float32(smem.rstd.ptr[wave])
                rstd = fx.Float32(fx.rocdl.rsq(T.f32, _raw(total / fx.Float32(float(H)) + eps)))
                fx.gpu.barrier()
            else:
                rstd = fx.Float32(smem.rstd.ptr[ii])
            sc = [[Vec(buffer_ops.buffer_load(scr, e * H + (tx + p * THREADS) * cols + h * 4, vec_width=4,
                                              dtype=fx.Float32)) for h in range_constexpr(2)]
                  for p in range_constexpr(passes)]
            nxt = []
            for p in range_constexpr(passes):
                v = unpack(raw[p])
                yv = [v[j] * rstd * fx.Float32(sc[p][j // 4][j % 4]) for j in range_constexpr(cols)]
                nb = unpack([Vec.from_elements([yv[2 * j], yv[2 * j + 1]], fx.Float32).to(fx.BFloat16)
                             .bitcast(fx.Int32)[0] for j in range_constexpr(cols // 2)])
                for j in range_constexpr(cols):
                    nxt.append(_raw(fx.Float32(st[p * cols + j]) + nb[j] * w))
            fin = yield nxt
        for p in range_constexpr(passes):
            acc = [fx.Float32(fin[p * cols + j]) for j in range_constexpr(cols)]
            packed = [Vec.from_elements([acc[2 * j], acc[2 * j + 1]], fx.Float32).to(fx.BFloat16)
                      .bitcast(fx.Int32)[0] for j in range_constexpr(cols // 2)]
            buffer_ops.buffer_store(Vec.from_elements(packed, fx.Int32), outr, (token * H + (tx + p * THREADS) * cols)
                                    // 2)

    @flyc.jit
    def launch(TID: fx.Tensor, TW: fx.Tensor, POS: fx.Tensor, SCALE: fx.Tensor, Y: fx.Tensor, SSQ: fx.Tensor,
               OUT: fx.Tensor, m: fx.Int32, rows: fx.Int32, eps_bits: fx.Int32, e_off: fx.Int32, stream: fx.Stream):
        kernel(TID, TW, POS, SCALE, Y, SSQ, OUT, m, rows, eps_bits, e_off).launch(
            grid=(m, 1, 1), block=(THREADS, 1, 1), stream=stream)
    launch.kernel_name = name
    return launch
