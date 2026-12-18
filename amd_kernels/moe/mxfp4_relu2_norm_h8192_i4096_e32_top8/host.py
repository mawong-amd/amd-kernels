# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Routed-expert host: weight layouts, the token-count dispatch and the launch chain: sort with the optional bf16
quant, then GEMM1 + GEMM2 + the normalizing combine in one launch."""
import struct
from dataclasses import dataclass

import torch

from amd_kernels.common.tensor_shim import _run_compiled
from amd_kernels.warm_up import entry

from . import prefill
from .kernel import (COMBINE_SPLIT_TOKENS, E, H, I, NE_MAX, READY_STRIDE, RING_BLOCK, SSQ_COLS, TOPK, W2R_SLICE,
                     W2R_SWAP_BIT, compile_combine, compile_experts, compile_gemm1, compile_gemm2, compile_sort,
                     max_blocks)

MAX_TOKENS = 1024
# Larger batches use the prefill reduction tree (benchmarks/moe/mxfp4_relu2_norm_h8192_i4096_e32_top8/benchmark_prefill.py).
PREFILL_ABOVE = 448
MAX_CALL_TOKENS = prefill.MAX_TOKENS
# the prefill path (``_experts_prefill``): (bm, GEMM1 prefetch, GEMM1 16-column tiles per wave, GEMM1 ring stages,
# GEMM2 columns, GEMM2 prefetch, GEMM2 ring stages, waves per workgroup, whole-line activation DMA, K steps per GEMM1
# stage); measured at 2K-32K tokens: benchmarks/moe/mxfp4_relu2_norm_h8192_i4096_e32_top8/sweep_prefill.py
PREFILL_CONFIG = (64, 3, 4, 3, 512, 3, 3, 8, True, 1)
# upper token bound -> (bm, GEMM1 K-waves, GEMM1 prefetch, GEMM1 16-column pairs per wave, GEMM1 ring stages,
# GEMM2 columns, GEMM2 prefetch, GEMM2 ring stages, cached weight loads for experts with several blocks (1 GEMM2,
# 2 GEMM1, 3 both), waves per workgroup, tokens per combine workgroup);
# measured under one TP8 + EP8 rank's uniform routing: benchmarks/moe/mxfp4_relu2_norm_h8192_i4096_e32_top8/sweep_dispatch.py
DISPATCH = (
    (161, (16, 4, 3, 2, 0, 128, 4, 0, 1, 4, 1)),
    # 162-256 tokens: 64-column GEMM1 tiles halve the activation re-reads of experts with several 16-row blocks
    (256, (16, 4, 3, 4, 0, 128, 4, 0, 1, 4, 1)),
    (512, (32, 1, 3, 4, 3, 256, 4, 3, 3, 4, 2)),
    (768, (32, 1, 3, 4, 3, 256, 4, 3, 3, 4, 3)),
    (MAX_TOKENS, (32, 1, 3, 4, 3, 256, 4, 3, 3, 4, 4)),
)
SORT_TIERS = (16, 32, 64, 128, 192, 256, 384, 448, 512, 768, MAX_TOKENS)
WARM_UP_TOKENS = tuple(sorted(set(SORT_TIERS) | {bound for bound, _ in DISPATCH} | {2 * MAX_TOKENS}))


# w2 in the row layout (``ExpertWeights.w2_rows``): up to 256 tokens, 256-column GEMM2 tiles (whole 128-byte lines of
# the slice rows) with the weights through a W2R_STAGES-stage LDS ring and the row skip; above, DISPATCH's tiles
DISPATCH_W2R = ((256, (16, 4, 3, 2, 0, 256, 4, 0, 1, 4, 1)),) + DISPATCH[1:]
W2R_STAGES = 4  # faster than 3 at 7-112 tokens: benchmark_experts.py --w2-rows --dead 0.75 --stages 3,4


def config_for(n_tokens: int, w2_rows: bool = False):
    return next(cfg for bound, cfg in (DISPATCH_W2R if w2_rows else DISPATCH) if n_tokens <= bound)


def _use_sorted_decode(n, ne, device, ring=False):
    # A tier that splits GEMM1 over K waves rounds differently before ReLU²: it keeps the fused launch.
    if (ne != E and not ring) or n > PREFILL_ABOVE or config_for(n)[1] != 1:
        return False
    props = torch.cuda.get_device_properties(device)
    return getattr(props, "gcnArchName", "").split(":")[0] == "gfx950"


def _eps_bits(eps: float) -> int:
    return struct.unpack("<i", struct.pack("<f", eps))[0]


# The row layout of w2's FP4 values (the e8m0 scales keep AITER's shuffled layout): per expert, per slice of W2R_SLICE
# output columns, one W2R_SLICE / 2-byte row per intermediate index i (byte j: output columns 2 j, low nibble, and
# 2 j + 1, high nibble, of the slice), so a GEMM2 tile reads only the rows its K steps need. On rows with bit
# W2R_SWAP_BIT of i set, the two 8-byte halves of every 16-byte chunk are swapped: a 32-lane ds_read_b64_tr_b4 phase
# covers rows r and r + 32, which then read opposite halves (all 64 banks). Same bytes as the shuffled layout.
_W2_BYTES = H * (I // 2)  # one expert's w2 codes (every layout)


def _w2v_unshuffle(w):
    """One expert's w2 codes in AITER's ``shuffle_weight_a16w4(.., 16, False)`` layout (flat u8) -> ``[H, I/2]``."""
    kt = I // 128
    return w.view(H // 16, kt, 4, 16, 16).permute(0, 3, 1, 2, 4).reshape(H, I // 2)


def _w2v_shuffle(w):
    """Inverse of ``_w2v_unshuffle``: flat u8 in AITER's layout."""
    kt = I // 128
    return w.reshape(H // 16, 16, kt, 4, 16).permute(0, 2, 3, 1, 4).reshape(-1)


def _w2v_half_swap(v):
    """``[slices, I, W2R_SLICE / 2]`` u8 -> the same with the 8-byte halves of each 16-byte chunk swapped on rows with
    bit ``W2R_SWAP_BIT`` of i set (an involution)."""
    v = v.reshape(H // W2R_SLICE, I, W2R_SLICE // 32, 2, 8)
    rows = ((torch.arange(I, device=v.device) >> W2R_SWAP_BIT) & 1).bool()
    out = v.clone()
    out[:, rows] = v[:, rows].flip(3)
    return out.reshape(H // W2R_SLICE, I, W2R_SLICE // 2)


def _w2v_to_rows(w):
    """One expert's checkpoint w2 codes ``[H, I/2]`` -> the row layout (flat u8, ``[slices][I][W2R_SLICE / 2]``)."""
    c = torch.stack((w & 15, w >> 4), dim=2).view(H // W2R_SLICE, W2R_SLICE // 2, 2, I)
    return _w2v_half_swap((c[:, :, 0] | (c[:, :, 1] << 4)).transpose(1, 2)).reshape(-1)


def _w2v_from_rows(v):
    """Inverse of ``_w2v_to_rows``: the checkpoint codes ``[H, I/2]``."""
    v = _w2v_half_swap(v.view(H // W2R_SLICE, I, W2R_SLICE // 2))
    c = torch.stack((v & 15, v >> 4), dim=3).permute(0, 2, 3, 1).reshape(H, I)
    return c[:, 0::2] | (c[:, 1::2] << 4)


def _w2_flat(w2):
    w = w2.view(torch.uint8).view(-1)
    n = w.numel() // _W2_BYTES
    assert w.numel() == n * _W2_BYTES
    return w, n


@torch.inference_mode()
def w2_shuffled_to_rows_(w2):
    """Re-lays a layer's w2 codes in place, one expert at a time (transient ~50 MB): AITER's shuffled layout (as vLLM
    serves it) -> the row layout. Shapes and dtypes stay; the scales are not touched."""
    w, n = _w2_flat(w2)
    for e in range(n):
        we = w[e * _W2_BYTES:(e + 1) * _W2_BYTES]
        we.copy_(_w2v_to_rows(_w2v_unshuffle(we)))



@dataclass
class ExpertWeights:
    """One layer's local experts (32 by default, up to ``NE_MAX`` with redundant experts) in the kernel layouts (a pure
    permutation of the checkpoint bytes)."""

    w1: torch.Tensor
    w1_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor
    w2_rows: bool = False  # w2 codes in the row layout (``w2_shuffled_to_rows_``); the scales are always shuffled

    @property
    def n_experts(self) -> int:
        return self.w1.numel() // (I * (H // 2))

    def first(self, n: int) -> "ExpertWeights":
        """Views of the first ``n`` experts (the layouts keep each expert's bytes contiguous)."""
        return ExpertWeights(*(t.view(-1)[: t.numel() // self.n_experts * n]
                               for t in (self.w1, self.w1_scale, self.w2, self.w2_scale)), self.w2_rows)  # fmt: skip

    @classmethod
    def from_row_major(cls, w1, w1_scale, w2, w2_scale, w2_rows=False) -> "ExpertWeights":
        """From the checkpoint layouts of ``reference`` (uint8 views of the packed FP4 and e8m0 tensors); once, before
        graph capture. Same bytes as AITER's ``shuffle_weight_a16w4`` / ``shuffle_scale_a16w4`` with
        ``gate_up=False``; ``w2_rows``: w2's codes in the row layout instead."""
        from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

        n = w1.shape[0]
        assert 1 <= n <= NE_MAX and w1.shape[1:] == (I, H // 2) and w2.shape[1:] == (H, I // 2)
        u8 = torch.uint8
        if w2_rows:
            w2c = torch.stack([_w2v_to_rows(w2.view(u8)[e]) for e in range(n)]).view(n, H, I // 2)
        else:
            w2c = shuffle_weight_a16w4(w2.view(u8), 16, False).view(u8).contiguous()
        return cls(
            shuffle_weight_a16w4(w1.view(u8), 16, False).view(u8).contiguous(),
            shuffle_scale_a16w4(w1_scale.view(u8).reshape(-1, H // 32), n, False).view(u8).contiguous(),
            w2c,
            shuffle_scale_a16w4(w2_scale.view(u8).reshape(-1, I // 32), n, False).view(u8).contiguous(),
            w2_rows,
        )

    @classmethod
    def from_shuffled(cls, w1, w1_scale, w2, w2_scale, w2_rows=False) -> "ExpertWeights":
        """Tensors already in those layouts (vLLM's AITER MXFP4 MoE weights): uint8 views, no copy. ``w2_rows``: w2's
        codes already re-laid to the row layout (``w2_shuffled_to_rows_``)."""
        u8 = torch.uint8
        w = cls(w1.view(u8), w1_scale.view(u8), w2.view(u8), w2_scale.view(u8), w2_rows)
        assert w.w1.numel() == w.n_experts * I * (H // 2) and w.w2.numel() == w.n_experts * H * (I // 2)
        return w


def _activation(x, x_scales):
    """(codes, scales, quantize): MXFP8 rows pass through, bf16 rows get quant workgroups in the routing launch."""
    if x.dtype == torch.bfloat16:
        assert x_scales is None and x.is_contiguous()
        dev = x.device
        return (torch.empty(x.shape, dtype=torch.uint8, device=dev),
                torch.empty((x.shape[0], H // 32), dtype=torch.uint8, device=dev), True)
    assert (x.dtype in (torch.float8_e4m3fn, torch.uint8) and x_scales is not None
            and x.is_contiguous() and x_scales.is_contiguous()
            and x_scales.shape == (x.shape[0], H // 32) and x_scales.element_size() == 1)
    return x.view(torch.uint8), x_scales.view(torch.uint8), False


def moe_sort(topk_ids, topk_weights, block_m, x=None, xq=None, xs=None, ne=E, expert_offset=0, ring_tables=None,
             ring_layer=0, slots=None):
    """Rows sorted by expert in blocks of ``block_m``: (ids, weights, block experts, [padded row count]); local expert
    ``topk_ids - expert_offset``, or with ``ring_tables`` the ring placement's (``kernel.compile_sort``), written to
    ``slots`` (int32 like ``topk_ids``). With bf16 ``x`` the launch also quantizes its rows into ``xq`` / ``xs``."""
    n = topk_ids.shape[0]
    tier = next(t for t in SORT_TIERS if n <= t)
    ms = max_blocks(tier, block_m, ne) * block_m
    dev = topk_ids.device
    ids = torch.empty(ms, dtype=torch.int32, device=dev)
    wts = torch.empty(ms, dtype=torch.float32, device=dev)
    eids = torch.empty(ms // block_m, dtype=torch.int32, device=dev)
    nv = torch.empty(1, dtype=torch.int32, device=dev)
    quant = x is not None
    flat = topk_ids.contiguous().int().view(-1)
    ring = ring_tables is not None
    assert not ring or (slots is not None and slots.shape == topk_ids.shape and slots.dtype == torch.int32)
    _run_compiled(compile_sort(block_m=block_m, max_tokens=tier, quant=quant, ne=ne, ring=ring), flat,
                  topk_weights.contiguous().float().view(-1), ids, wts, eids, nv, x.view(-1) if quant else flat,
                  xq.view(-1) if quant else flat, xs.view(-1) if quant else flat,
                  ring_tables.view(-1) if ring else flat, slots.view(-1) if ring else flat, n, expert_offset,
                  ring_layer, torch.cuda.current_stream())
    return ids, wts, eids, nv


def gemm1_relu2_quant(x_codes, x_scales, w, ids, eids, nv, *, bm, kw, pf, rows, ni=2, nbuf=0, nwv=4, hot=False, ks=1, wpe=0, afull=False):
    """Sorted rows' ReLU² MXFP8 intermediate in GEMM2's operand layout (``reference.unpack_rows`` gives
    ``[rows, 4096]`` e4m3 codes and ``[rows, 128]`` e8m0)."""
    n = x_codes.shape[0]
    q = torch.empty(rows * I, dtype=torch.uint8, device=x_codes.device)
    s = torch.empty(rows * (I // 32), dtype=torch.uint8, device=x_codes.device)
    ne = w.n_experts
    exe = compile_gemm1(kw=kw, pf=pf, bm=bm, ni=ni, nbuf=nbuf, nwv=nwv, ne=ne, hot=hot, ks=ks, wpe=wpe, afull=afull)
    _run_compiled(exe, x_codes.view(torch.uint8).view(-1),
                  x_scales.view(torch.uint8).view(-1), w.w1.view(-1), w.w1_scale.view(-1), q, s,
                  ids, eids, nv, n, rows, max_blocks(n, bm, ne), torch.cuda.current_stream())
    return q, s


# ``relu2_gemm1_mxfp8``: the prefill GEMM1 tile; XCD-contiguous row blocks keep an expert's blocks in one L2
_BM, _PF1, _NI1, _NB1, _, _, _, _NWV, _AFULL, _KS1 = PREFILL_CONFIG
TP_GEMM1_CONFIG = dict(kw=1, pf=_PF1, bm=_BM, ni=_NI1, nbuf=_NB1, nwv=_NWV, hot=True, ks=_KS1, afull=_AFULL, xcd=True)


def _relu2_gemm1_mxfp8(x, x_scales, w1, w1_scale, topk_ids, *, out_codes=None, out_scales=None):
    from aiter.fused_moe import moe_sorting

    n, top_k = topk_ids.shape
    ne, cols = w1.shape[0], w1.shape[1]
    assert top_k == TOPK and cols in (512, 1024) and w1.numel() == ne * cols * (H // 2)
    xq, xs, quant = _activation(x, x_scales)
    assert not quant
    dev = x.device
    routes = n * TOPK
    out_codes = torch.empty((routes, cols), dtype=torch.uint8, device=dev) if out_codes is None else out_codes
    out_scales = torch.empty((routes, cols // 32), dtype=torch.uint8, device=dev) if out_scales is None else out_scales
    assert out_codes.shape == (routes, cols) and out_scales.shape == (routes, cols // 32)
    assert out_codes.is_contiguous() and out_scales.is_contiguous()
    cfg = TP_GEMM1_CONFIG
    # the package's sorts scan at most NE_MAX experts per wave
    ones = torch.ones((n, TOPK), dtype=torch.float32, device=dev)
    sid, _, eids, nv, _ = moe_sorting(topk_ids, ones, ne, H, torch.bfloat16, block_size=cfg["bm"], expert_mask=None,
                                      accumulate=False)
    _run_compiled(compile_gemm1(ne=ne, icols=cols, route_out=True, **cfg), xq.view(-1), xs.view(-1),
                  w1.view(torch.uint8).view(-1), w1_scale.view(torch.uint8).view(-1),
                  out_codes.view(torch.uint8).view(-1), out_scales.view(torch.uint8).view(-1), sid.view(-1),
                  eids.view(-1), nv.view(-1), n, routes, eids.numel(), torch.cuda.current_stream())
    return out_codes, out_scales


def _gemm1_mode(x, x_scales, w1, w1_scale, topk_ids, **kwargs):
    return w1.shape[0], w1.shape[1]


def _gemm1_inputs(mode, n, x, x_scales, w1, w1_scale, topk_ids, **kwargs):
    dev = x.device
    return (torch.zeros((n, H), dtype=x.dtype, device=dev), torch.zeros((n, H // 32), dtype=x_scales.dtype, device=dev),
            w1, w1_scale, torch.zeros((n, TOPK), dtype=torch.int32, device=dev)), {}


relu2_gemm1_mxfp8 = entry("moe/mxfp4_relu2_norm_h8192_i4096_e32_top8/tp_gemm1", mode=_gemm1_mode,
                          sizes=lambda mode: (64,), inputs=_gemm1_inputs)(_relu2_gemm1_mxfp8)
relu2_gemm1_mxfp8.__doc__ = """Stage 1 of a tensor-parallel rank's routed experts: route ``r = token * 8 + slot``'s
ReLU² intermediate over the rank's columns of every expert's W1, quantized to MXFP8 from fp32, as ``(codes [routes,
cols] u8 e4m3, scales [routes, cols / 32] u8 e8m0)``, row-major (``reference.relu2_gemm1_mxfp8``). ``x`` /
``x_scales``: the tokens' MXFP8 rows; ``w1`` / ``w1_scale``: ``[experts, cols, 4096]`` packed FP4 and its e8m0 in
AITER's ``shuffle_weight_a16w4`` / ``shuffle_scale_a16w4`` layouts (``gate_up=False``); ``topk_ids`` ``[n, 8]`` int32
in ``[0, experts)``. ``out_codes`` / ``out_scales`` may be the caller's buffers. CUDA-graph safe."""


# ``relu2_gemm2_mxfp8``: the prefill GEMM2 tile on gathered rows, XCD-contiguous tiles as the TP GEMM1
_, _, _, _, _TN2, _PF2, _NB2, _, _, _ = PREFILL_CONFIG
TP_GEMM2_CONFIG = dict(bm=_BM, tn=_TN2, pf=_PF2, nbuf=_NB2, nwv=_NWV, hot=True, xcd=True)


def _relu2_gemm2_mxfp8(codes, scales, w2, w2_scale, topk_ids, *, out=None):
    from aiter.fused_moe import moe_sorting

    n, top_k = topk_ids.shape
    ne, cols = w2.shape[0], w2.shape[1]
    routes = n * TOPK
    assert top_k == TOPK and w2.numel() == ne * cols * (I // 2)
    if codes.dim() == 3:  # the [tp, rows, I / tp] slots of an all-gather, as strided views
        tp, _, width = codes.shape
        stride = codes.stride(0) // width
        assert codes.shape[1] == routes and codes.stride()[1:] == (width, 1) and tp * width == I
        assert codes.stride(0) % width == 0 and stride >= routes
        assert scales.shape == (tp, routes, width // 32) and scales.stride() == (stride * (width // 32), width // 32, 1)
    else:
        width, stride = I, routes
        assert codes.shape == (routes, I) and scales.shape == (routes, I // 32)
        assert codes.is_contiguous() and scales.is_contiguous()
    span = ((I // width - 1) * stride + routes) * width  # bytes from the first route's row to past the last one's
    dev = codes.device
    out = torch.empty((routes, cols), dtype=torch.bfloat16, device=dev) if out is None else out
    assert out.shape == (routes, cols) and out.dtype == torch.bfloat16 and out.is_contiguous()
    cfg = TP_GEMM2_CONFIG
    ones = torch.ones((n, TOPK), dtype=torch.float32, device=dev)
    sid, wts, eids, nv, _ = moe_sorting(topk_ids, ones, ne, H, torch.bfloat16, block_size=cfg["bm"], expert_mask=None,
                                        accumulate=False)
    u8 = torch.uint8
    _run_compiled(compile_gemm2(ne=ne, ocols=cols, gather=width, **cfg),
                  codes.view(u8).as_strided((span,), (1,)), scales.view(u8).as_strided((span // 32,), (1,)),
                  w2.view(u8).view(-1), w2_scale.view(u8).view(-1), out.view(-1), sid.view(-1), wts.view(-1),
                  eids.view(-1), nv.view(-1), n, stride, eids.numel(), torch.cuda.current_stream())
    return out


def _gemm2_mode(codes, scales, w2, w2_scale, topk_ids, **kwargs):
    return w2.shape[0], w2.shape[1], codes.shape[-1]


def _gemm2_inputs(mode, n, codes, scales, w2, w2_scale, topk_ids, **kwargs):
    dev = codes.device
    routes, width = n * TOPK, mode[2]
    tp = I // width
    return (torch.zeros((tp, routes, width), dtype=codes.dtype, device=dev).squeeze(0),
            torch.zeros((tp, routes, width // 32), dtype=scales.dtype, device=dev).squeeze(0), w2, w2_scale,
            torch.zeros((n, TOPK), dtype=torch.int32, device=dev)), {}


relu2_gemm2_mxfp8 = entry("moe/mxfp4_relu2_norm_h8192_i4096_e32_top8/tp_gemm2", mode=_gemm2_mode,
                          sizes=lambda mode: (64,), inputs=_gemm2_inputs)(_relu2_gemm2_mxfp8)
relu2_gemm2_mxfp8.__doc__ = """Stage 2 of a tensor-parallel rank's routed experts: route ``r = token * 8 + slot``'s
unnormalized output over the rank's rows of every expert's W2, ``bf16(q @ w2[e].T)`` (fp32 sums), as ``[routes, cols]``
(``reference.relu2_gemm2_mxfp8``). ``codes`` / ``scales``: the whole MXFP8 intermediate (e4m3 or u8, e8m0 u8) as
``[routes, 4096]`` / ``[routes, 128]`` rows, or as the ``[tp, routes, 4096 / tp]`` / ``[tp, routes, 128 / tp]`` K blocks
of an all-gather's slots (views whose dim 0 may stride over more rows; 4096 / tp a multiple of 512), read with ordinary
loads (the caller makes the landed bytes visible, e.g. an uncached buffer after the arrival wait); ``w2`` /
``w2_scale``: ``[experts, cols, 4096]`` packed FP4 and its e8m0 in AITER's ``shuffle_weight_a16w4`` /
``shuffle_scale_a16w4`` layouts (``gate_up=False``); ``topk_ids`` ``[n, 8]`` int32 in ``[0, experts)``. ``out`` may be
the caller's buffer. CUDA-graph safe."""


def gemm2_slots(q, s, w, ids, wts, eids, nv, n_tokens, *, bm, tn, pf, nbuf=0, hot=False, nwv=4):
    """Unnormalized bf16 slots ``[n_tokens, 8, 8192]``."""
    out = torch.zeros((n_tokens, TOPK, H), dtype=torch.bfloat16, device=q.device)
    ne = w.n_experts
    exe = compile_gemm2(tn=tn, bm=bm, pf=pf, nbuf=nbuf, hot=hot, nwv=nwv, ne=ne)
    _run_compiled(exe, q, s, w.w2.view(-1), w.w2_scale.view(-1),
                  out.view(-1), ids, wts, eids, nv, n_tokens, q.numel() // I, max_blocks(n_tokens, bm, ne),
                  torch.cuda.current_stream())
    return out


def combine_slots(slots, topk_ids, topk_weights, norm_scale, eps, ne=E):
    """The normalizing, route-weighted slot sum of ``slots`` ``[n, 8, 8192]`` (``reference.experts_reference``), with
    the reduction tree of the fused launch for ``n`` tokens."""
    out = torch.empty((slots.shape[0], H), dtype=torch.bfloat16, device=slots.device)
    threads = 64 * config_for(slots.shape[0])[9]
    _run_compiled(compile_combine(ne=ne, threads=threads), topk_ids.contiguous().int().view(-1),
                  topk_weights.contiguous().float().view(-1), norm_scale.contiguous().float().view(-1),
                  slots.view(-1), out.view(-1), slots.shape[0], _eps_bits(eps), torch.cuda.current_stream())
    return out


_arenas: dict = {}


def ready_counters(device):
    """The device's counters of the fused launch (``kernel.compile_experts``): zero between calls, one per process;
    two calls must not run concurrently on one device."""
    arena = _arenas.get(device)
    if arena is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("the first call on a device allocates the ready counters: run it before graph capture")
        arena = _arenas[device] = torch.zeros((max_blocks(MAX_TOKENS, 16, NE_MAX) + 1) * READY_STRIDE // 4,
                                              dtype=torch.int32, device=device)
    return arena


def mxfp4_experts(x, x_scales, w: ExpertWeights, topk_weights, topk_ids, norm_scale, eps, *, return_slots=False,
                  out=None, expert_offset=0, ring_tables=None, ring_layer=0):
    """The 8 routed experts of each token, normalized per expert and route-weighted. ``x``: MXFP8 e4m3 ``[n, 8192]``
    with its e8m0 ``x_scales`` ``[n, 256]``, or bf16 ``[n, 8192]`` with ``x_scales`` None (quantized in the sort
    launch); ``topk_ids`` ``[n, 8]`` expert ids, local expert ``topk_ids - expert_offset`` (the first global id of this
    rank's experts, so the router's global ids serve as they are); one outside [0, ne) (padding row, expert of another
    rank) is not routed, ne = ``w.n_experts``; ``topk_weights`` FP32; ``norm_scale`` FP32 ``[ne, 8192]``. Returns bf16
    ``[n, 8192]`` (into ``out`` when given, contiguous), or with ``return_slots`` the unnormalized slots
    ``[n, 8, 8192]`` (zero where not routed). With ``ring_tables`` (int32, ``kernel`` T_* layout) the global ids run
    on the ring placement of MoE layer ``ring_layer`` (``kernel.compile_sort``; ``w`` and ``norm_scale`` hold the
    rank's experts, then its copy slots), and the call adds the experts it runs to the layer's ``T_COUNT`` words of
    ``ring_tables``; above ``PREFILL_ABOVE`` tokens the rank's own experts run expert-parallel and count nothing."""
    n = x.shape[0]
    ne = w.n_experts
    assert not (w.w2_rows and return_slots)
    assert x.shape[1] == H and topk_ids.shape == (n, TOPK) and 1 <= n <= MAX_CALL_TOKENS
    assert norm_scale.shape == (ne, H) and norm_scale.dtype == torch.float32 and norm_scale.is_contiguous()
    assert n <= MAX_TOKENS or not return_slots
    ring_sorted = ring_tables is not None and n <= PREFILL_ABOVE and _use_sorted_decode(n, ne, x.device, ring=True)
    if not return_slots and ring_sorted:
        # the sort launch places the routes on the ring (every pair's local slot), the sorted GEMMs run every slot
        xq, xs, quant = _activation(x, x_scales)
        slots = torch.empty_like(topk_ids, dtype=torch.int32)
        moe_sort(topk_ids, topk_weights, config_for(n)[0], *((x, xq, xs) if quant else ()), ne=ne,
                 expert_offset=expert_offset, ring_tables=ring_tables, ring_layer=ring_layer, slots=slots)
        if out is None:
            out = torch.empty((n, H), dtype=torch.bfloat16, device=x.device)
        assert out.shape == (n, H) and out.dtype == torch.bfloat16 and out.is_contiguous()
        return _experts_prefill(xq, xs, w, topk_weights, slots, norm_scale, eps, out, 0)
    if not return_slots and (n > PREFILL_ABOVE or _use_sorted_decode(n, ne, x.device)):
        if ring_tables is not None:
            w, norm_scale = w.first(RING_BLOCK), norm_scale[:RING_BLOCK]
        if out is None:
            out = torch.empty((n, H), dtype=torch.bfloat16, device=x.device)
        assert out.shape == (n, H) and out.dtype == torch.bfloat16 and out.is_contiguous()
        return _experts_prefill(x, x_scales, w, topk_weights, topk_ids, norm_scale, eps, out, expert_offset)
    cfg = config_for(n, w.w2_rows)
    bm, kw, pf1, ni, nb1, tn, pf2, nb2, hot, nwv, cw = cfg
    xq, xs, quant = _activation(x, x_scales)
    slots = None if ring_tables is None else torch.empty_like(topk_ids, dtype=torch.int32)
    ids, wts, eids, nv = moe_sort(topk_ids, topk_weights, bm, *((x, xq, xs) if quant else ()), ne=ne,
                                  expert_offset=expert_offset, ring_tables=ring_tables, ring_layer=ring_layer,
                                  slots=slots)
    if slots is not None:
        topk_ids, expert_offset = slots, 0
    if return_slots:
        q, s = gemm1_relu2_quant(xq, xs, w, ids, eids, nv, bm=bm, kw=kw, pf=pf1, rows=ids.numel(), ni=ni, nbuf=nb1,
                                 nwv=nwv, hot=bool(hot & 2))
        return gemm2_slots(q, s, w, ids, wts, eids, nv, n, bm=bm, tn=tn, pf=pf2, nbuf=nb2, hot=bool(hot & 1),
                           nwv=nwv)
    rows = ids.numel()
    dev = x.device
    skip = w.w2_rows and n <= DISPATCH_W2R[0][0]
    # with skip, GEMM1's live-column masks (one dword per block and 32-row K block) follow the rows' codes
    q = torch.empty(rows * I + (rows // bm) * (I // 32) * 4 * skip, dtype=torch.uint8, device=dev)
    s = torch.empty(rows * (I // 32), dtype=torch.uint8, device=dev)
    split = n <= COMBINE_SPLIT_TOKENS
    ssq = (H // SSQ_COLS) * 2 if split else 0  # bf16 elements of GEMM2's fp32 square sums per slot row
    slots = torch.empty(n * TOPK * (H + ssq), dtype=torch.bfloat16, device=dev)
    if out is None:
        out = torch.empty((n, H), dtype=torch.bfloat16, device=dev)
    assert out.shape == (n, H) and out.dtype == torch.bfloat16 and out.is_contiguous()
    exe = compile_experts(bm=bm, kw=kw, pf1=pf1, ni=ni, nb1=nb1, tn2=tn, pf2=pf2, nb2=nb2, hot=bool(hot & 1),
                          nwv=nwv, cw=cw, ne=ne, hot1=bool(hot & 2), split=split,
                          w2r=int(w.w2_rows), nbw=W2R_STAGES, skip=skip)
    _run_compiled(exe, xq.view(-1), xs.view(-1), w.w1.view(-1), w.w1_scale.view(-1), q, s, w.w2.view(-1),
                  w.w2_scale.view(-1), slots, out.view(-1), topk_ids.contiguous().int().view(-1),
                  topk_weights.contiguous().float().view(-1), norm_scale.view(-1), ids, wts, eids, nv,
                  ready_counters(dev), n, rows, max_blocks(n, bm, ne), _eps_bits(eps), expert_offset,
                  torch.cuda.current_stream())
    return out


def route_sort(topk_ids, topk_weights, block_m, ne=E, expert_offset=0, x=None, xq=None, xs=None):
    """Prefill-size routing sort (``prefill``): (ids, weights, block experts, padded row count, ``POS`` ``[n, 8]``);
    with bf16 ``x`` the first launch also quantizes its rows into ``xq`` / ``xs``."""
    n = topk_ids.shape[0]
    dev = topk_ids.device
    nb = max_blocks(n, block_m, ne)
    rows = nb * block_m
    ids = torch.empty(rows, dtype=torch.int32, device=dev)
    wts = torch.empty(rows, dtype=torch.float32, device=dev)
    eids = torch.empty(nb, dtype=torch.int32, device=dev)
    nv = torch.empty(1, dtype=torch.int32, device=dev)
    pos = torch.empty((n, TOPK), dtype=torch.int32, device=dev)
    cnt = torch.empty(ne * prefill.MAX_CHUNKS, dtype=torch.int32, device=dev)
    tid = topk_ids.contiguous().view(-1)
    if tid.dtype != torch.int32:
        tid = tid.int()
    tw = topk_weights.contiguous().view(-1)
    if tw.dtype != torch.float32:
        tw = tw.float()
    quant = x is not None
    stream = torch.cuda.current_stream()
    _run_compiled(prefill.compile_route_count(ne=ne, quant=quant), tid, cnt, x.view(-1) if quant else tid,
                  xq.view(-1) if quant else tid, xs.view(-1) if quant else tid, n, expert_offset, stream)
    _run_compiled(prefill.compile_route_place(block_m=block_m, ne=ne), tid, tw, cnt, ids, wts, eids, pos.view(-1), nv,
                  n, expert_offset, rows, stream)
    return ids, wts, eids, nv, pos, tid, tw


_prefill_arenas: dict = {}


def prefill_ready_counters(device, block_m):
    """The ready counters of ``prefill.compile_gemms_sorted`` (zero between calls, one call at a time per device)."""
    key = (device, block_m)
    arena = _prefill_arenas.get(key)
    if arena is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("the first prefill call on a device allocates its counters: run it before graph capture")
        arena = _prefill_arenas[key] = torch.zeros(
            (max_blocks(prefill.MAX_TOKENS, block_m, NE_MAX) + 1) * READY_STRIDE // 4, dtype=torch.int32, device=device)
    return arena


def _experts_prefill_fused(x, x_scales, w, topk_weights, topk_ids, norm_scale, eps, out, expert_offset, cfg):
    n = x.shape[0]
    ne = w.n_experts
    bm, pf1, ni, nb1, tn, pf2, nb2, nwv, afull, ks = cfg
    xq, xs, quant = _activation(x, x_scales)
    ids, wts, eids, nv, pos, tid, tw = route_sort(topk_ids, topk_weights, bm, ne, expert_offset,
                                                  *((x, xq, xs) if quant else ()))
    rows = ids.numel()
    dev = x.device
    q = torch.empty(rows * I, dtype=torch.uint8, device=dev)
    s = torch.empty(rows * (I // 32), dtype=torch.uint8, device=dev)
    y = torch.empty((rows, H), dtype=torch.bfloat16, device=dev)
    ssq = torch.empty((rows, H // tn), dtype=torch.float32, device=dev)
    stream = torch.cuda.current_stream()
    _run_compiled(prefill.compile_gemms_sorted(bm=bm, pf1=pf1, ni=ni, nb1=nb1, tn2=tn, pf2=pf2, nb2=nb2, nwv=nwv, ne=ne,
                                               afull=afull, ks=ks, w2r=int(w.w2_rows)),
                  xq.view(-1), xs.view(-1), w.w1.view(-1), w.w1_scale.view(-1), q, s, w.w2.view(-1),
                  w.w2_scale.view(-1), y.view(torch.int32).view(-1), ssq.view(-1), ids, wts, eids, nv,
                  prefill_ready_counters(dev, bm), n, rows, max_blocks(n, bm, ne), stream)
    combine = prefill.compile_combine_sorted(parts=H // tn, ne=ne, decode_tree=n <= PREFILL_ABOVE)
    _run_compiled(combine, tid, tw, pos.view(-1), norm_scale.view(-1),
                  y.view(torch.int32).view(-1), ssq.view(-1), out.view(-1), n, rows, _eps_bits(eps), expert_offset,
                  stream)
    return out


def _experts_prefill(x, x_scales, w, topk_weights, topk_ids, norm_scale, eps, out, expert_offset):
    return _experts_prefill_fused(x, x_scales, w, topk_weights, topk_ids, norm_scale, eps, out, expert_offset,
                                  PREFILL_CONFIG)


def _mode(x, x_scales, *args, **kwargs):
    """What a call fixes about its kernels besides the row count (``amd_kernels.warm_up``): bf16 or MXFP8 rows,
    slots or the combined rows, the local expert count, the ring placement, the w2 layout."""
    return (x.dtype == torch.bfloat16, bool(kwargs.get("return_slots", False)), args[0].n_experts,
            kwargs.get("ring_tables") is not None, args[0].w2_rows)


def _inputs(mode, n, x, x_scales, w, topk_weights, topk_ids, norm_scale, eps, **kwargs):
    dev = x.device
    xn = torch.zeros((n, H), dtype=x.dtype, device=dev)
    sn = None if x_scales is None else torch.zeros((n, H // 32), dtype=x_scales.dtype, device=dev)
    return (xn, sn, w, torch.ones((n, TOPK), device=dev), torch.zeros((n, TOPK), dtype=torch.int32, device=dev),
            norm_scale, eps), {k: v for k, v in kwargs.items() if k != "out"}  # ``out`` holds the caller's row count


mxfp4_experts = entry(
    "moe/mxfp4_relu2_norm_h8192_i4096_e32_top8",
    mode=_mode,
    sizes=lambda mode: tuple(t for t in WARM_UP_TOKENS if t <= MAX_TOKENS) if mode[1] else WARM_UP_TOKENS,
    inputs=_inputs,
)(mxfp4_experts)
