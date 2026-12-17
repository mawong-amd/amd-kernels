# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Graph replay of ``qkv_norm_rope_insert`` against the served chain (vLLM ``rocm_unquantized_gemm_impl`` with AITER
on, ``fused_qk_norm_rope``, ``reshape_and_cache_flash``) per decode row count, sliding and global layers: one graph of
calls over distinct weight copies totalling more than 800 MB (cold HBM on every call, as in serving), 10 replays x 7
rounds, minimum and median us per call.
Run: python3 benchmarks/attention/bf16_qkv_norm_rope_insert_n1280_k8192_d128/benchmark_qkv_norm_rope_insert.py
     [--rows M ...] [--global]
"""
import argparse
import math
import os

import torch

from amd_kernels.attention.bf16_qkv_norm_rope_insert_n1280_k8192_d128 import (
    norm_rope_insert,
    pack_weight,
    qkv_norm_rope_insert,
)

D, K = 128, 8192
STREAM = torch.cuda.Stream()


def timing(fn, per, iters=10, rounds=7):
    with torch.cuda.stream(STREAM):
        fn()
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=STREAM):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(rounds):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(iters):
            g.replay()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1e3 / iters / per)
    ts.sort()
    return ts[0], ts[len(ts) // 2]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, nargs="*",
                   default=[7, 14, 28, 56, 72, 112, 144, 192, 224, 288, 336, 384, 448, 512])
    p.add_argument("--global", dest="glob", action="store_true")
    a = p.parse_args()
    sliding = not a.glob
    os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    torch.manual_seed(0)
    copies = math.ceil(800e6 / (1280 * K * 2))
    ws = [(torch.randn(1280, K, device="cuda") * 0.02).bfloat16() for _ in range(copies)]
    wps = [pack_weight(w) for w in ws]
    qw, kw = torch.rand(D, device="cuda") + 0.5, torch.rand(D, device="cuda") + 0.5
    inv = 1.0 / (1e6 ** (torch.arange(0, D, 2, device="cuda", dtype=torch.float32) / D))
    fr = torch.outer(torch.arange(1 << 19, device="cuda", dtype=torch.float32), inv)
    cs = torch.cat([fr.cos(), fr.sin()], -1).contiguous()
    bs, nb = 32, 8192
    kv = torch.zeros(nb, 1, bs, 2 * D, device="cuda", dtype=torch.bfloat16 if sliding else torch.uint8)
    kc, vc = kv.transpose(1, 2).split(D, dim=-1)
    if not sliding:
        kc, vc = kc.view(torch.float8_e4m3fn), vc.view(torch.float8_e4m3fn)
    one = torch.ones((), device="cuda")
    print(f"{'sliding (RoPE, bf16 cache)' if sliding else 'global (no RoPE, e4m3 cache)'}; {copies} weight copies")
    print("   M  chain us (min/med)   fused us (min/med)   saved us  speedup   stock GEMM + tail us (min/med)")
    for m in a.rows:
        x = torch.randn(m, K, device="cuda").bfloat16()
        pos = torch.randint(0, 1 << 19, (m,), device="cuda")
        slots = torch.randperm(nb * bs, device="cuda")[:m]
        out = torch.empty(m, 1280, device="cuda", dtype=torch.bfloat16)

        def chain():
            for w in ws:
                qkv = rocm_unquantized_gemm_impl(x, w, None)
                torch.ops._C.fused_qk_norm_rope(qkv, 8, 1, 1, D, 1e-12, qw, kw, cs if sliding else None, False,
                                                pos if sliding else None)
                torch.ops._C_cache_ops.reshape_and_cache_flash(
                    qkv[:, 1024:1152].view(m, 1, D), qkv[:, 1152:].view(m, 1, D), kc, vc, slots,
                    "auto" if sliding else "fp8", one, one)

        def fused():
            for wp in wps:
                qkv_norm_rope_insert(x, wp, out, pos, slots, cs, qw, kw, 1e-12, kc, vc, one, one, sliding=sliding)

        def gemm_tail():
            for w in ws:
                qkv = rocm_unquantized_gemm_impl(x, w, None)
                norm_rope_insert(qkv, pos, slots, cs, qw, kw, 1e-12, kc, vc, one, one, sliding=sliding)

        tc, tf, tt = timing(chain, copies), timing(fused, copies), timing(gemm_tail, copies)
        print(f"{m:4d}  {tc[0]:7.2f} / {tc[1]:7.2f}    {tf[0]:7.2f} / {tf[1]:7.2f}    {tc[0] - tf[0]:7.2f}  "
              f"{tc[0] / tf[0]:6.2f}x   {tt[0]:7.2f} / {tt[1]:7.2f}", flush=True)
