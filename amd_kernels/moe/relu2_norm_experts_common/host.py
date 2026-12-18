# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Gate-only ReLU² MXFP4 routed experts with each expert's output RMSNorm before the top-k sum (Amazon Ergo): one
rank's experts, routed by (hidden, per-rank intermediate, top_k) (``_ROUTES``); the fused expert-parallel MoE
(dispatch, both GEMMs and the normalizing combine in one launch per rank), routed by (ranks, hidden, intermediate,
top_k) (``_FUSED_EP``); the GEMM1 and GEMM2 of a tensor-parallel rank's slice of every expert, routed by (hidden,
columns, top_k) (``_TP_GEMM1``) and (intermediate, columns, top_k) (``_TP_GEMM2``); and a tensor-parallel group's whole
routed experts (sort, both GEMMs and the combine, every exchange inside one launch), routed by (ranks, hidden,
intermediate, top_k) (``_TP_FUSED``)."""

import torch

from amd_kernels.routes import Routes, Rows, first, prepare

_ROUTES = Routes(
    "relu2_norm_experts",
    {(8192, 4096, 8): "amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8"},
    ("hidden", "inter", "top_k"),
)
_FUSED_EP = Routes(
    "relu2_norm_expert_parallel",
    {(r, 8192, 4096, 8): "amd_kernels.moe.fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8" for r in (2, 4, 8)},
    ("ranks", "hidden", "inter", "top_k"),
)
_TP_GEMM1 = Routes(
    "relu2_gemm1_mxfp8",
    {(8192, c, 8): "amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8" for c in (512, 1024)},
    ("hidden", "columns", "top_k"),
)
_TP_GEMM2 = Routes(
    "relu2_gemm2_mxfp8",
    {(4096, c, 8): "amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8" for c in (1024, 2048)},
    ("inter", "columns", "top_k"),
)
_TP_FUSED = Routes(
    "relu2_norm_tensor_parallel",
    {(r, 8192, 4096, 8): "amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8" for r in (4, 8)},
    ("ranks", "hidden", "inter", "top_k"),
)
# the rows measured faster than vLLM's TP chain, per group size (vllm-project/vllm#75153)
_TP_FUSED_ROWS = {8: Rows((1, 56)), 4: Rows((21, 56))}
# measured against the stage 1 vLLM serves (benchmarks/moe/mxfp4_relu2_norm_h8192_i4096_e32_top8/benchmark_tp_gemm1.py)
_TP_GEMM1_ROWS = Rows((1024, 16384))
# measured against the stage 2 vLLM serves (benchmarks/moe/mxfp4_relu2_norm_h8192_i4096_e32_top8/benchmark_tp_gemm2.py)
_TP_GEMM2_ROWS = Rows((1024, 16384))
_OP = _ROUTES.op
_EP_OP = _FUSED_EP.op
_G1_OP = _TP_GEMM1.op
_G2_OP = _TP_GEMM2.op
_TPF_OP = _TP_FUSED.op
_SCALE_DTYPES = (torch.uint8,) + ((torch.float8_e8m0fnu,) if hasattr(torch, "float8_e8m0fnu") else ())


def relu2_norm_experts_shapes() -> frozenset:
    """(hidden, per-rank intermediate, top_k) keys."""
    return _ROUTES.shapes()


def _static(hidden: int, inter: int, top_k: int, local_experts: int, tokens: int) -> str | None:
    key = (hidden, inter, top_k)
    reason = _ROUTES.blocker(key)
    if reason is not None:
        return reason
    host = _ROUTES.package(key).host
    return first(
        None if 1 <= local_experts <= host.NE_MAX else f"{_OP}: {local_experts} local experts outside 1..{host.NE_MAX}",
        None if 1 <= tokens <= host.MAX_CALL_TOKENS else f"{_OP}: {tokens} tokens outside 1..{host.MAX_CALL_TOKENS}",
    )


def _key(w13, top_k: int):
    """(hidden, intermediate, top_k) of gate-only w1 ``[experts, I, H / 2]`` (packed FP4)."""
    return (2 * w13.shape[-1], w13.shape[-2], top_k)


def relu2_norm_expert_weights(w13, w13_scale, w2, w2_scale, top_k: int, *, shuffled: bool = False,
                              w2_rows: bool = False):  # fmt: skip
    """One layer's local experts in the kernel layouts; once, before graph capture. From the row-major checkpoint
    layouts (w1 [experts, I, H / 2], w2 [experts, H, I / 2] packed FP4 with e8m0 scales), or with ``shuffled`` the
    tensors as they are (no copy): AITER's ``shuffle_weight_a16w4`` / ``shuffle_scale_a16w4`` bytes with
    ``gate_up=False``. ``w2_rows``: w2's codes in the row layout whose decode GEMM2 skips the rows ReLU² zeroes (with
    ``shuffled``, already re-laid by ``prepare_relu2_norm_expert_weights``)."""
    pkg = _ROUTES.package(_key(w13, top_k))
    make = pkg.ExpertWeights.from_shuffled if shuffled else pkg.ExpertWeights.from_row_major
    return make(w13, w13_scale, w2, w2_scale, w2_rows)


def prepare_relu2_norm_expert_weights(w13, w13_scale, w2, w2_scale, top_k: int, *, shuffled: bool = False,
                                      tokens: int = 1, w2_rows: bool = False):  # fmt: skip
    """``relu2_norm_expert_weights``, or the reason no package serves these experts for up to ``tokens`` rows.
    ``shuffled`` and ``w2_rows``: re-lay ``w2`` into the row layout in place (no second copy; the tensor then serves
    this op only)."""
    hidden, inter, top_k = _key(w13, top_k)

    def make():
        if shuffled and w2_rows:
            _ROUTES.package((hidden, inter, top_k)).w2_shuffled_to_rows_(w2)
        return relu2_norm_expert_weights(w13, w13_scale, w2, w2_scale, top_k, shuffled=shuffled, w2_rows=w2_rows)

    return prepare(_static(hidden, inter, top_k, w13.shape[0], tokens), make)


def relu2_norm_experts_blocker(x, x_scales, w, topk_weights, topk_ids, norm_scale, eps, *, out=None,
                               expert_offset: int = 0, **kwargs) -> str | None:  # fmt: skip
    """None when a package serves this call (``w`` from ``relu2_norm_expert_weights``), else why not."""
    key = _ROUTES.owner(type(w))
    if key is None:
        return f"{_OP}: weights {type(w).__name__} not built by relu2_norm_expert_weights"
    if x.ndim != 2 or x.shape[1] != key[0] or not x.is_contiguous():
        return f"{_OP}: x must be contiguous [rows, {key[0]}]"
    n = x.shape[0]
    host = _ROUTES.package(key).host
    if x_scales is None:
        x_reason = None if x.dtype == torch.bfloat16 else f"{_OP}: x without scales must be bf16"
    else:
        scale_dtypes = (torch.uint8,) + ((torch.float8_e8m0fnu,) if hasattr(torch, "float8_e8m0fnu") else ())
        x_reason = first(
            None if x.dtype in (torch.float8_e4m3fn, torch.uint8) else f"{_OP}: x with scales must be e4m3 or uint8",
            None if (x_scales.ndim == 2 and tuple(x_scales.shape) == (n, key[0] // 32)
                     and x_scales.dtype in scale_dtypes and x_scales.is_contiguous())
            else f"{_OP}: x_scales must be contiguous e8m0 [rows, {key[0] // 32}]",
        )
    return first(
        _static(*key, w.n_experts, n),
        x_reason,
        None if not (kwargs.get("return_slots", False) and n > host.MAX_TOKENS)
        else f"{_OP}: return_slots requires rows <= {host.MAX_TOKENS}",
        None if not (kwargs.get("return_slots", False) and w.w2_rows) else f"{_OP}: return_slots reads w2 shuffled",
        None if tuple(topk_ids.shape) == (n, key[2]) else f"{_OP}: topk_ids must be [rows, {key[2]}]",
        None if tuple(topk_weights.shape) == (n, key[2]) and topk_weights.dtype == torch.float32
        else f"{_OP}: topk_weights must be fp32 [rows, {key[2]}]",
        None if (norm_scale.dtype == torch.float32 and norm_scale.is_contiguous()
                 and tuple(norm_scale.shape) == (w.n_experts, key[0])) else
        f"{_OP}: norm_scale must be contiguous fp32 [{w.n_experts}, {key[0]}]",
        None if out is None or (out.dtype == torch.bfloat16 and out.is_contiguous() and tuple(out.shape) == (n, key[0]))
        else f"{_OP}: out must be contiguous bf16 [rows, {key[0]}]",
    )


def relu2_norm_experts(x, x_scales, w, topk_weights, topk_ids, norm_scale, eps, **kwargs):
    """The route-weighted sum of each row's experts, every expert's output RMS-normalized with its ``norm_scale`` row
    first; ``w`` from ``relu2_norm_expert_weights`` (it names the package); as the shape package's
    ``mxfp4_experts`` (``out``, ``expert_offset``)."""
    key = _ROUTES.owner(type(w))
    if key is None:
        raise ValueError(f"{_OP}: weights {type(w).__name__} not built by relu2_norm_expert_weights")
    return _ROUTES.package(key).mxfp4_experts(x, x_scales, w, topk_weights, topk_ids, norm_scale, eps, **kwargs)


def relu2_norm_expert_parallel_shapes() -> frozenset:
    """(world, hidden, per-expert intermediate, top_k) keys."""
    return _FUSED_EP.shapes()


def relu2_norm_expert_parallel_blocker(rank: int, world: int, group, device, *, hidden: int, inter: int, top_k: int,
                                       experts_per_rank: int = 32, max_tokens: int = 1024) -> str | None:  # fmt: skip
    """None when the fused EP MoE serves this layer on one node for up to ``max_tokens`` rows per rank. A collective:
    decide it the same on every rank (from the global maximum of tokens per rank)."""
    key = (world, hidden, inter, top_k)
    reason = _FUSED_EP.blocker(key)
    if reason is not None:
        return reason
    host = _FUSED_EP.package(key).host
    return first(
        None if 1 <= experts_per_rank <= host.NE_MAX else f"{_EP_OP}: {experts_per_rank} experts per rank outside "
        f"1..{host.NE_MAX}",
        None if max_tokens <= host.MAX_TOKENS else f"{_EP_OP}: {max_tokens} tokens per rank above {host.MAX_TOKENS}",
    )


def relu2_norm_expert_parallel(rank: int, world: int, group, device, *, hidden: int, inter: int, top_k: int,
                               experts_per_rank: int = 32, max_tokens: int = 1024):  # fmt: skip
    """One rank's fused EP MoE (IPC pool, control words, scratch): a collective, created on every rank before graph
    capture, one per process for every layer. ``ep(x, x_scales, w, topk_weights, topk_ids, norm_scale, eps, out=None,
    rows_hint=None, fp8_return=False)`` runs a layer (``w`` from ``relu2_norm_expert_weights``); ``ep.warm_up(w)``
    compiles every token tier (a collective)."""
    key = (world, hidden, inter, top_k)
    return _FUSED_EP.package(key).ExpertParallel(rank, world, group, device, epr=experts_per_rank)


def prepare_relu2_norm_expert_parallel(rank: int, world: int, group, device, *, hidden: int, inter: int, top_k: int,
                                       experts_per_rank: int = 32, max_tokens: int = 1024):  # fmt: skip
    """``relu2_norm_expert_parallel``'s object, or the reason the fused EP MoE does not serve this layer."""
    kw = dict(hidden=hidden, inter=inter, top_k=top_k, experts_per_rank=experts_per_rank, max_tokens=max_tokens)
    return prepare(relu2_norm_expert_parallel_blocker(rank, world, group, device, **kw),
                   lambda: relu2_norm_expert_parallel(rank, world, group, device, **kw))


def relu2_norm_tensor_parallel_shapes() -> frozenset:
    """(ranks, hidden, per-expert intermediate, top_k) keys."""
    return _TP_FUSED.shapes()


def relu2_norm_tensor_parallel_blocker(rank: int, world: int, group, device, *, hidden: int, inter: int, top_k: int,
                                       rows: int | None = None) -> str | None:  # fmt: skip
    """None when the tensor-parallel fused launch serves this layer on one node (with ``rows``: a step of that many
    rows, identical on every rank). A collective: decide it the same on every rank."""
    key = (world, hidden, inter, top_k)
    reason = _TP_FUSED.blocker(key)
    if reason is not None or rows is None:
        return reason
    return _TP_FUSED_ROWS[world].blocker(_TPF_OP, rows)


def relu2_norm_tensor_parallel(rank: int, world: int, group, device, *, hidden: int, inter: int, top_k: int):
    """One rank's tensor-parallel fused MoE (IPC pool, control words, scratch): a collective, created on every rank
    before graph capture, one per process for every layer. ``tp(x_codes, x_scales, w1, w1_scale, w2, w2_scale,
    topk_weights, topk_ids, norm_scale, eps, shared=None, shared_scale=None, out=None)`` runs a layer;
    ``tp.warm_up(...)`` compiles every variant and checks the group (a collective); ``tp.poll_errors(lag)`` reads the
    group's sticky error (``tp.PEER_ERROR``: the same step on every rank) as of ``lag`` polls earlier, without a host
    sync once the host runs that far ahead."""
    key = (world, hidden, inter, top_k)
    return _TP_FUSED.module(key, "tp").TensorParallelExperts(rank, world, group, device)


def prepare_relu2_norm_tensor_parallel(rank: int, world: int, group, device, *, hidden: int, inter: int,
                                       top_k: int):  # fmt: skip
    """``relu2_norm_tensor_parallel``'s object, or the reason the tensor-parallel fused launch does not serve this
    layer."""
    kw = dict(hidden=hidden, inter=inter, top_k=top_k)
    return prepare(relu2_norm_tensor_parallel_blocker(rank, world, group, device, **kw),
                   lambda: relu2_norm_tensor_parallel(rank, world, group, device, **kw))


def relu2_gemm1_mxfp8_shapes() -> frozenset:
    """(hidden, columns of each expert's W1 on the rank, top_k) keys."""
    return _TP_GEMM1.shapes()


def relu2_gemm1_mxfp8_blocker(x, x_scales, w1, w1_scale, topk_ids, *, out_codes=None,
                              out_scales=None) -> str | None:  # fmt: skip
    """None when a package serves this tensor-parallel GEMM1 call, else why not."""
    if w1.ndim != 3 or topk_ids.ndim != 2:
        return f"{_G1_OP}: w1 must be [experts, columns, hidden / 2] and topk_ids [rows, top_k]"
    hidden, cols, top_k = key = (2 * w1.shape[2], w1.shape[1], topk_ids.shape[1])
    n, routes = topk_ids.shape[0], topk_ids.numel()
    return first(
        _TP_GEMM1.blocker(key),
        _TP_GEMM1_ROWS.blocker(_G1_OP, n),
        None if (x.dtype in (torch.float8_e4m3fn, torch.uint8) and tuple(x.shape) == (n, hidden)
                 and x.is_contiguous()) else f"{_G1_OP}: x must be contiguous e4m3 or uint8 [rows, {hidden}]",
        None if (x_scales is not None and x_scales.dtype in _SCALE_DTYPES
                 and tuple(x_scales.shape) == (n, hidden // 32) and x_scales.is_contiguous())
        else f"{_G1_OP}: x_scales must be contiguous e8m0 [rows, {hidden // 32}]",
        None if w1.element_size() == 1 and w1.is_contiguous() else f"{_G1_OP}: w1 must be contiguous packed FP4",
        None if (w1_scale.element_size() == 1 and w1_scale.is_contiguous()
                 and w1_scale.numel() == w1.shape[0] * cols * (hidden // 32))
        else f"{_G1_OP}: w1_scale must be contiguous e8m0 of [experts, {cols}, {hidden // 32}]",
        None if topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()
        else f"{_G1_OP}: topk_ids must be contiguous int32",
        None if out_codes is None or (out_codes.element_size() == 1 and out_codes.is_contiguous()
                                      and tuple(out_codes.shape) == (routes, cols))
        else f"{_G1_OP}: out_codes must be contiguous 1-byte [routes, {cols}]",
        None if out_scales is None or (out_scales.element_size() == 1 and out_scales.is_contiguous()
                                       and tuple(out_scales.shape) == (routes, cols // 32))
        else f"{_G1_OP}: out_scales must be contiguous 1-byte [routes, {cols // 32}]",
    )


def relu2_gemm1_mxfp8(x, x_scales, w1, w1_scale, topk_ids, **kwargs):
    """A tensor-parallel rank's GEMM1 + ReLU² + MXFP8 over its columns of every expert, route-major (the package's
    ``relu2_gemm1_mxfp8``): ``(codes [routes, columns], scales [routes, columns / 32])``."""
    key = (2 * w1.shape[2], w1.shape[1], topk_ids.shape[1])
    return _TP_GEMM1.package(key).relu2_gemm1_mxfp8(x, x_scales, w1, w1_scale, topk_ids, **kwargs)


def relu2_gemm2_mxfp8_shapes() -> frozenset:
    """(intermediate, output columns of each expert's W2 on the rank, top_k) keys."""
    return _TP_GEMM2.shapes()


def _gemm2_rows_blocker(codes, scales, routes: int, inter: int) -> str | None:
    """Rows ``[routes, inter]`` / ``[routes, inter / 32]``, or the ``[tp, routes, inter / tp]`` K blocks of slots."""
    one = codes.element_size() == 1 and scales.element_size() == 1
    if codes.ndim == 2:
        ok = (one and tuple(codes.shape) == (routes, inter) and tuple(scales.shape) == (routes, inter // 32)
              and codes.is_contiguous() and scales.is_contiguous())
        return None if ok else f"{_G2_OP}: codes / scales must be contiguous 1-byte [routes, {inter}] / [.., /32]"
    if codes.ndim != 3 or scales.ndim != 3:
        return f"{_G2_OP}: codes / scales must be rows (2-D) or K blocks (3-D)"
    tp, width = codes.shape[0], codes.shape[2]
    if not (one and tp * width == inter and width % 512 == 0 and tuple(codes.shape) == (tp, routes, width)
            and tuple(scales.shape) == (tp, routes, width // 32)):
        return (f"{_G2_OP}: K blocks must be 1-byte [tp, routes, {inter} / tp] / [.., {inter // 32} / tp] with "
                f"{inter} / tp a multiple of 512")
    stride = codes.stride(0) // width
    if not (codes.stride()[1:] == (width, 1) and codes.stride(0) == stride * width and stride >= routes
            and scales.stride() == (stride * (width // 32), width // 32, 1)):
        return f"{_G2_OP}: K blocks must be dense rows, the blocks of codes and scales the same rows apart"
    if ((tp - 1) * stride + routes) * width >= 2**31:
        return f"{_G2_OP}: K blocks span 2 GiB or more"
    return None


def relu2_gemm2_mxfp8_blocker(codes, scales, w2, w2_scale, topk_ids, *, out=None) -> str | None:
    """None when a package serves this tensor-parallel GEMM2 call, else why not."""
    if w2.ndim != 3 or topk_ids.ndim != 2:
        return f"{_G2_OP}: w2 must be [experts, columns, intermediate / 2] and topk_ids [rows, top_k]"
    inter, cols, top_k = key = (2 * w2.shape[2], w2.shape[1], topk_ids.shape[1])
    n, routes = topk_ids.shape[0], topk_ids.numel()
    return first(
        _TP_GEMM2.blocker(key),
        _TP_GEMM2_ROWS.blocker(_G2_OP, n),
        _gemm2_rows_blocker(codes, scales, routes, inter),
        None if w2.element_size() == 1 and w2.is_contiguous() else f"{_G2_OP}: w2 must be contiguous packed FP4",
        None if (w2_scale.element_size() == 1 and w2_scale.is_contiguous()
                 and w2_scale.numel() == w2.shape[0] * cols * (inter // 32))
        else f"{_G2_OP}: w2_scale must be contiguous e8m0 of [experts, {cols}, {inter // 32}]",
        None if topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()
        else f"{_G2_OP}: topk_ids must be contiguous int32",
        None if out is None or (out.dtype == torch.bfloat16 and out.is_contiguous()
                                and tuple(out.shape) == (routes, cols))
        else f"{_G2_OP}: out must be contiguous bf16 [routes, {cols}]",
    )


def relu2_gemm2_mxfp8(codes, scales, w2, w2_scale, topk_ids, **kwargs):
    """A tensor-parallel rank's GEMM2 over its output columns of every expert from the MXFP8 intermediate, as rows or
    as an all-gather's K blocks (the package's ``relu2_gemm2_mxfp8``): unnormalized bf16 ``[routes, columns]``."""
    key = (2 * w2.shape[2], w2.shape[1], topk_ids.shape[1])
    return _TP_GEMM2.package(key).relu2_gemm2_mxfp8(codes, scales, w2, w2_scale, topk_ids, **kwargs)
