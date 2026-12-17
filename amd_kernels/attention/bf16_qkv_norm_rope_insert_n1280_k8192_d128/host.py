# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Host side of the fused attention prologue: the load-time weight layout, the tile by row count, the workspace, the
launch."""
import functools

import torch

from amd_kernels.warm_up import entry

from .kernel import DUMMY_OFF, N, K, compile_qkv_norm_rope_insert, counter_words, slab_floats
from .norm_rope_insert import compile_norm_rope_insert

MAX_ROWS = 512
# rows (upper bound) -> (mt, wn, wk, ng, s, depth, ring), the fastest tile per tier (sweep_tiles.py in benchmarks/)
CONFIGS = [
    (8, (1, 2, 4, 1, 4, 4, 3)),
    (16, (1, 1, 4, 2, 4, 8, 6)),
    (32, (2, 4, 2, 1, 8, 12, 4)),
    (48, (1, 2, 4, 1, 2, 12, 3)),
    (64, (2, 2, 2, 2, 4, 8, 3)),
    (96, (2, 2, 4, 1, 2, 12, 3)),
    (128, (3, 4, 2, 1, 4, 12, 2)),
    (160, (3, 4, 1, 1, 4, 8, 6)),
    (192, (4, 4, 2, 1, 4, 8, 3)),
    (256, (6, 4, 2, 1, 4, 4, 3)),
    (384, (4, 4, 2, 1, 2, 4, 3)),
    (448, (5, 4, 2, 1, 2, 4, 3)),
    (MAX_ROWS, (6, 4, 2, 1, 2, 4, 3)),
]
_WORKSPACE: dict = {}


def pack_weight(w: torch.Tensor) -> torch.Tensor:
    """The load-time layout of the [1280, 8192] bf16 wqkv weight (``gemm/bf16_skinny_common``'s: [N / 16 row groups,
    K / 32, 4 lane groups, 16 rows, 8 K]); a permutation of the same bytes."""
    n, k = w.shape
    assert w.dtype == torch.bfloat16 and (n, k) == (N, K)
    return w.view(n // 16, 16, k // 32, 4, 8).permute(0, 2, 3, 1, 4).contiguous().view(n, k)


def config_for(m: int) -> tuple:
    for rows, cfg in CONFIGS:
        if m <= rows:
            return cfg
    raise ValueError(f"{m} rows > {MAX_ROWS}")


def _workspace(dev, stream, slab_n: int):
    """The (slab, counters) of one device and stream, sized for every row count of ``CONFIGS`` (the counters reset
    themselves)."""
    ws = _WORKSPACE.get((dev, stream))
    if ws is None or ws[0].numel() < slab_n:
        assert ws is None or not torch.cuda.is_current_stream_capturing(), "workspace grows inside graph capture"
        slab = max([slab_n] + [slab_floats(c[0], c[4], -(-rows // (16 * c[0]))) for rows, c in CONFIGS])
        ws = (torch.empty(slab, dtype=torch.float32, device=dev),
              torch.zeros(counter_words(-(-MAX_ROWS // 16)), dtype=torch.int32, device=dev))
        _WORKSPACE[(dev, stream)] = ws
    return ws


@functools.cache
def _kernel(cfg: tuple, sliding: bool, block_size: int):
    return compile_qkv_norm_rope_insert(*cfg, sliding, block_size)


def _run(exe, *args):
    import flydsl.compiler as flyc

    cf = getattr(exe, "_cf", None)
    if cf is None:
        exe._cf = flyc.compile(exe, *args)
    else:
        cf(*args)


def _qkv_norm_rope_insert(x, wp, out, positions, slots, cos_sin_cache, q_weight, k_weight, eps, k_cache, v_cache,
                          k_scale, v_scale, *, sliding: bool, cfg: tuple | None = None):
    """``out`` [M, 1280] bf16 = norm / RoPE of x @ W^T, K / V inserted into ``k_cache`` / ``v_cache``
    ([blocks, block_size, 1, 128] views of one cache: same strides; bf16 for sliding layers, e4m3 for global ones).
    ``positions`` int64 [>= M]; ``slots`` int64 (rows >= len or slot < 0 are not inserted)."""
    m = x.shape[0]
    assert x.shape[1] == K and x.dtype == torch.bfloat16 and x.is_contiguous() and wp.shape == (N, K)
    assert out.shape == (m, N) and out.is_contiguous()
    assert k_cache.stride() == v_cache.stride() and k_cache.shape[2] == 1 and k_cache.stride(-1) == 1
    if m == 0:
        return out
    cfg = cfg or config_for(m)
    mt = cfg[0]
    mtiles = -(-m // (16 * mt))
    assert m <= MAX_ROWS, m
    slab, cnt = _workspace(x.device, torch.cuda.current_stream().cuda_stream, slab_floats(mt, cfg[4], mtiles))
    exe = _kernel(cfg[:7], sliding, k_cache.shape[1])
    es = k_cache.element_size()
    st = torch.cuda.current_stream()
    _run(exe, x.data_ptr(), wp.data_ptr(), out.data_ptr(), slab.data_ptr(), cnt.data_ptr(), m,
         positions.data_ptr(), slots.data_ptr(), cos_sin_cache.data_ptr() if sliding else 0, q_weight.data_ptr(),
         k_weight.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), k_scale.data_ptr(), v_scale.data_ptr(),
         k_cache.stride(0) * es, k_cache.stride(1) * es, min(slots.numel(), m), float(eps), mtiles, st)
    return out


def _mode(x, wp, out, positions, slots, cos_sin_cache, q_weight, k_weight, eps, k_cache, v_cache, k_scale, v_scale,
          *, sliding, cfg=None):
    return (sliding, k_cache.shape[1])


def _inputs(mode, n, x, wp, out, positions, slots, cos_sin_cache, q_weight, k_weight, eps, k_cache, v_cache, k_scale,
            v_scale, *, sliding, cfg=None):
    dev = x.device
    return ((torch.zeros(n, K, dtype=torch.bfloat16, device=dev), wp,
             torch.empty(n, N, dtype=torch.bfloat16, device=dev), torch.zeros(n, dtype=torch.int64, device=dev),
             torch.full((n,), -1, dtype=torch.int64, device=dev), cos_sin_cache, q_weight, k_weight, eps, k_cache,
             v_cache, k_scale, v_scale), {"sliding": sliding})


WARMUP_ROWS = [rows for rows, _ in CONFIGS]

qkv_norm_rope_insert = entry("attention/bf16_qkv_norm_rope_insert_n1280_k8192_d128", mode=_mode,
                             sizes=lambda mode: WARMUP_ROWS, inputs=_inputs)(_qkv_norm_rope_insert)


@functools.cache
def _tail_kernel(sliding: bool, block_size: int):
    return compile_norm_rope_insert(sliding, block_size)


def _norm_rope_insert(qkv, positions, slots, cos_sin_cache, q_weight, k_weight, eps, k_cache, v_cache, k_scale,
                      v_scale, *, sliding: bool):
    """In place on a bf16 qkv [M, 1280] GEMM output: the fused kernel's tail (norm, RoPE, K / V insert) alone."""
    m = qkv.shape[0]
    assert qkv.shape == (m, N) and qkv.dtype == torch.bfloat16 and qkv.is_contiguous()
    assert k_cache.stride() == v_cache.stride() and k_cache.shape[2] == 1 and k_cache.stride(-1) == 1
    if m == 0:
        return qkv
    _, cnt = _workspace(qkv.device, torch.cuda.current_stream().cuda_stream, 0)
    es = k_cache.element_size()
    _run(_tail_kernel(sliding, k_cache.shape[1]), qkv.data_ptr(), m, positions.data_ptr(), slots.data_ptr(),
         cos_sin_cache.data_ptr() if sliding else 0, q_weight.data_ptr(), k_weight.data_ptr(), k_cache.data_ptr(),
         v_cache.data_ptr(), k_scale.data_ptr(), v_scale.data_ptr(), k_cache.stride(0) * es, k_cache.stride(1) * es,
         min(slots.numel(), m), float(eps), cnt.data_ptr() + DUMMY_OFF, torch.cuda.current_stream())
    return qkv


def _tail_mode(qkv, positions, slots, cos_sin_cache, q_weight, k_weight, eps, k_cache, v_cache, k_scale, v_scale, *,
               sliding):
    return (sliding, k_cache.shape[1])


def _tail_inputs(mode, n, qkv, positions, slots, cos_sin_cache, q_weight, k_weight, eps, k_cache, v_cache, k_scale,
                 v_scale, *, sliding):
    dev = qkv.device
    return ((torch.zeros(n, N, dtype=torch.bfloat16, device=dev), torch.zeros(n, dtype=torch.int64, device=dev),
             torch.full((n,), -1, dtype=torch.int64, device=dev), cos_sin_cache, q_weight, k_weight, eps, k_cache,
             v_cache, k_scale, v_scale), {"sliding": sliding})


norm_rope_insert = entry("attention/bf16_qkv_norm_rope_insert_n1280_k8192_d128.tail", mode=_tail_mode,
                         sizes=lambda mode: [1], inputs=_tail_inputs)(_norm_rope_insert)
