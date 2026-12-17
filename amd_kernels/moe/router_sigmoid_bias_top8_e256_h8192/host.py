# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Host side of the Ergo router: the load-time gate layout, the row-count dispatch, the workspaces, the warm-up."""
import struct
from dataclasses import dataclass

import torch

from amd_kernels.common.tensor_shim import _run_compiled
from amd_kernels.warm_up import entry

from . import decode, prefill
from . import sort as _sort
from .reference import E, H, NE, TOPK, max_blocks, shuffle_weight, unshuffle_weight

DECODE_MAX = decode.MAX_M
MAX_TOKENS = 32768
EXPERTS_FUSED_MAX = 448  # the experts' fused launch (``PREFILL_ABOVE``; above it: prefill launches on 64-row blocks)


def block_m_for(n: int) -> int:
    """The row block of the experts' sort for ``n`` tokens (``mxfp4_relu2_norm_h8192_i4096_e32_top8.host``)."""
    return 16 if n <= 256 else 32 if n <= EXPERTS_FUSED_MAX else 64


def supports(w: torch.Tensor, bias: torch.Tensor | None = None) -> bool:
    ok = tuple(w.shape) == (E, H) and w.dtype == torch.bfloat16 and w.is_contiguous()
    return ok and (bias is None or (tuple(bias.shape) == (E,) and bias.dtype == torch.float32 and bias.is_contiguous()))


def shuffle_weight_(w: torch.Tensor) -> torch.Tensor:
    """``shuffle_weight`` in place: ``w`` keeps its storage and holds the kernels' layout."""
    ws = shuffle_weight(w)
    w.copy_(ws)
    del ws
    return w


@dataclass
class Routing:
    """One call's routing: the top-8 (``topk_weights`` fp32, ``topk_ids`` int32 global ids, [n, 8]), the local experts'
    sort (``ids`` token | slot << 24, ``weights``, ``block_experts``, ``num_valid`` [1]; rows ``max_blocks(n, block_m) *
    block_m``; None without the sort) and the MXFP8 rows (``codes`` e4m3 [n, 8192] uint8, ``scales`` e8m0 [n, 256]
    uint8)."""

    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    ids: torch.Tensor | None
    weights: torch.Tensor | None
    block_experts: torch.Tensor | None
    num_valid: torch.Tensor | None
    codes: torch.Tensor
    scales: torch.Tensor
    block_m: int | None


def make_routing(n: int, device, block_m: int | None = None, sort: bool = True) -> Routing:
    """Output buffers of one call of ``n`` rows (``sort``: with the sort's)."""
    i32, u8 = torch.int32, torch.uint8
    if not sort:
        return Routing(torch.empty(n, TOPK, dtype=torch.float32, device=device),
                       torch.empty(n, TOPK, dtype=i32, device=device), None, None, None, None,
                       torch.empty(n, H, dtype=u8, device=device), torch.empty(n, H // 32, dtype=u8, device=device),
                       None)
    bm = block_m or block_m_for(n)
    rows = max_blocks(n, bm) * bm
    return Routing(torch.empty(n, TOPK, dtype=torch.float32, device=device), torch.empty(n, TOPK, dtype=i32, device=device),
                   torch.empty(rows, dtype=i32, device=device), torch.empty(rows, dtype=torch.float32, device=device),
                   torch.empty(rows // bm, dtype=i32, device=device), torch.empty(1, dtype=i32, device=device),
                   torch.empty(n, H, dtype=u8, device=device), torch.empty(n, H // 32, dtype=u8, device=device), bm)


def _bits(v: float) -> int:
    return struct.unpack("<i", struct.pack("<f", v))[0]


_WORK: dict = {}


def _workspace(key, make):
    ws = _WORK.get(key)
    if ws is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("the router's first call of a row tier allocates its workspace: warm it up before "
                               "graph capture")
        ws = _WORK[key] = make()
    return ws


def _decode_workspace(device, mt: int, sort: bool):
    """The partial slabs + published routes and the epoch words (zero, never reset: each call advances each by one) of
    one (device, row tier, mode): a call writes every word another workgroup polls (``decode`` module docstring), and
    only a call with the sort publishes routes, so each mode has its own. Per device, not per stream: graph capture
    runs on its own stream."""
    return _workspace(("decode", device.index, mt, sort), lambda: (
        torch.zeros(decode.partial_bytes(mt), dtype=torch.uint8, device=device),
        torch.zeros(decode.FLAG_WORDS, dtype=torch.int32, device=device)))


def _count_table(device):
    return _workspace(("count", device.index), lambda: torch.empty(
        (MAX_TOKENS // _sort.TT) * NE, dtype=torch.int32, device=device))


def _route(x, w, bias, routed_scaling_factor=1.0, *, expert_offset: int = 0, out: Routing | None = None,
           sort: bool = True):
    """The routing of ``x`` bf16 [n, 8192] (n <= 32768) for one expert-parallel rank's 32 experts from
    ``expert_offset``: gate ``w`` in ``shuffle_weight``'s layout, fp32 correction ``bias`` [256]; ``Routing``
    (``out`` when given, made by ``make_routing(n, .., sort=sort)``). ``sort=False`` leaves out the local experts' sort,
    for callers that sort the top-8 themselves. One launch up to ``DECODE_MAX`` rows, two above (one without the sort).
    Deterministic, no atomics into outputs, CUDA-graph safe; one call at a time per device (the workspace)."""
    n = x.shape[0]
    assert x.ndim == 2 and x.shape[1] == H and x.dtype == torch.bfloat16 and x.is_contiguous()
    assert supports(w, bias) and x.device == w.device and 1 <= n <= MAX_TOKENS
    if out is None:
        out = make_routing(n, x.device, sort=sort)
    assert out.topk_ids.shape == (n, TOPK) and out.codes.shape == (n, H) and (out.ids is not None) == sort
    bm = out.block_m or 16
    rows = out.ids.numel() if sort else 0
    assert not sort or rows == max_blocks(n, bm) * bm
    sorted_out = (out.ids, out.weights, out.block_experts, out.num_valid) if sort else (out.topk_ids,) * 4
    stream = torch.cuda.current_stream()
    scale = _bits(routed_scaling_factor)
    if n <= DECODE_MAX:
        mt = (n + 15) // 16
        part, flags = _decode_workspace(x.device, mt, sort)
        _run_compiled(decode.compile_route_decode(mt, bm, sort=sort), x.data_ptr(), w.data_ptr(), bias.data_ptr(),
                      part.data_ptr(), flags.data_ptr(), out.codes.data_ptr(), out.scales.data_ptr(),
                      out.topk_weights.data_ptr(), out.topk_ids.data_ptr(), *(t.data_ptr() for t in sorted_out), n,
                      expert_offset, scale, rows, stream)
        return out
    cnt = _count_table(x.device)
    tiles = (n + _sort.TT - 1) // _sort.TT
    _run_compiled(prefill.compile_route_prefill(), x.data_ptr(), w.data_ptr(), bias.data_ptr(), out.codes.data_ptr(),
                  out.scales.data_ptr(), out.topk_weights.data_ptr(), out.topk_ids.data_ptr(), cnt.data_ptr(), n,
                  expert_offset, scale, stream)
    if not sort:
        return out
    _run_compiled(_sort.compile_scatter(bm), out.topk_ids.data_ptr(), out.topk_weights.data_ptr(), cnt.data_ptr(),
                  out.ids.data_ptr(), out.weights.data_ptr(), out.block_experts.data_ptr(), out.num_valid.data_ptr(), n,
                  expert_offset, tiles, rows, rows // bm, stream)
    return out


def sort_routes(topk_ids, topk_weights, block_m: int, expert_offset: int = 0, out: Routing | None = None):
    """The local experts' sort alone (count + scatter launches) of a given top-8, any n <= 32768; for tests and for
    callers with their own top-8."""
    n = topk_ids.shape[0]
    out = out or make_routing(n, topk_ids.device, block_m)
    rows = out.ids.numel()
    stream = torch.cuda.current_stream()
    cnt = _count_table(topk_ids.device)
    tiles = (n + _sort.TT - 1) // _sort.TT
    ids, wts = topk_ids.contiguous().int(), topk_weights.contiguous().float()
    _run_compiled(_sort.compile_count(), ids.data_ptr(), cnt.data_ptr(), n, expert_offset, tiles, stream)
    _run_compiled(_sort.compile_scatter(block_m), ids.data_ptr(), wts.data_ptr(), cnt.data_ptr(), out.ids.data_ptr(),
                  out.weights.data_ptr(), out.block_experts.data_ptr(), out.num_valid.data_ptr(), n, expert_offset,
                  tiles, rows, rows // block_m, stream)
    return out


WARM_UP_TOKENS = tuple(16 * mt for mt in range(1, DECODE_MAX // 16 + 1)) + (EXPERTS_FUSED_MAX + 1,)


def _mode(x, w, bias, routed_scaling_factor=1.0, *, expert_offset=0, out=None, sort=True):
    return (sort,)


def _inputs(mode, n, x, w, bias, routed_scaling_factor=1.0, *, expert_offset=0, out=None, sort=True):
    return (torch.zeros(n, H, dtype=torch.bfloat16, device=x.device), w, bias, routed_scaling_factor), {
        "expert_offset": expert_offset, "sort": mode[0]}


router_sigmoid_bias_top8_e256_h8192 = entry(
    "moe/router_sigmoid_bias_top8_e256_h8192", mode=_mode, sizes=lambda mode: WARM_UP_TOKENS, inputs=_inputs)(_route)

__all__ = ["DECODE_MAX", "Routing", "block_m_for", "make_routing", "router_sigmoid_bias_top8_e256_h8192",
           "shuffle_weight", "shuffle_weight_", "sort_routes", "supports", "unshuffle_weight"]
