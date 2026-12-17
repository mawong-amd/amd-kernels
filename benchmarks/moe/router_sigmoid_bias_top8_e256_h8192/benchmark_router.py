# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Graph replay of the Ergo routing (gate GEMM, top-8, the local experts' sort, MXFP8 rows) against vLLM's path for
TP8 + EP8: GateLinear's fp32-out GEMM (the Triton fp32 kernel up to 32 rows, else torch.mm), ``biased_grouped_topk``
(8 groups), then the experts' sort + quant launch (decode) or quant launch + device-side torch sort (prefill).
Decode: one graph of 80 calls over 80 gate copies (320 MB > the 256 MB MALL: the gate comes from HBM every call, as in
serving); prefill: 4 copies (the activations alone exceed the MALL). Median us of the rounds.
Run: python3 benchmarks/moe/router_sigmoid_bias_top8_e256_h8192/benchmark_router.py [decode|prefill] [M ...]
"""
import os
import statistics
import sys

import torch

os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")

from amd_kernels.common.tensor_shim import _run_compiled
from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8 import host as eh
from amd_kernels.moe.router_sigmoid_bias_top8_e256_h8192 import (make_routing, router_sigmoid_bias_top8_e256_h8192,
                                                                  shuffle_weight)

SCALE = 2.828
EOFF = 96


def timing(calls, rounds=15, reps=5):
    for f in calls[:2]:
        f()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for f in calls:
            f()
    g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(rounds):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(reps):
            g.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1000 / (reps * len(calls)))
    return statistics.median(ts)


def run(mode, ms):
    from aiter import biased_grouped_topk
    from vllm.model_executor.layers.fused_moe.router.gate_linear import fp32_router_gemm_dispatch_impl

    torch.manual_seed(0)
    copies = 80 if mode == "decode" else 4
    gates = [(torch.randn(256, 8192, device="cuda") * 0.02).bfloat16() for _ in range(copies)]
    shuffled = [shuffle_weight(w) for w in gates]
    bias = torch.randn(256, device="cuda") * 0.05
    scratch = [torch.zeros(1, device="cuda") for _ in range(copies)]
    print(f"launch floor (one trivial kernel in the graph): {timing([lambda s=s: s.add_(1) for s in scratch]):.2f} us")
    print(f"{'M':>6} {'baseline':>9} {'new':>8} {'speedup':>8}")
    for m in ms:
        x = torch.randn(m, 8192, device="cuda").bfloat16()
        out = make_routing(m, x.device)
        new = timing([lambda w=w: router_sigmoid_bias_top8_e256_h8192(x, w, bias, SCALE, expert_offset=EOFF, out=out)
                      for w in shuffled])
        tw = torch.empty(m, 8, device="cuda")
        ti = torch.empty(m, 8, dtype=torch.int32, device="cuda")
        xq = torch.empty(m, 8192, dtype=torch.uint8, device="cuda")
        xs = torch.empty(m, 256, dtype=torch.uint8, device="cuda")
        if m <= eh.MAX_TOKENS:
            bm = eh.config_for(m)[0]

            def stock(w):
                lg = fp32_router_gemm_dispatch_impl(x, w, False)
                biased_grouped_topk(lg, bias, tw, ti, 8, 8, True, SCALE)
                eh.moe_sort(ti, tw, bm, x, xq, xs, ne=32, expert_offset=EOFF)
        else:
            quant = eh.compile_quant()

            def stock(w):
                lg = torch.mm(x, w.T, out_dtype=torch.float32)
                biased_grouped_topk(lg, bias, tw, ti, 8, 8, True, SCALE)
                _run_compiled(quant, x.view(-1), xq.view(-1), xs.view(-1), m, torch.cuda.current_stream())
                eh.sort_rows(ti, tw, 64, ne=32, expert_offset=EOFF)
        base = timing([lambda w=w: stock(w) for w in gates])
        print(f"{m:6d} {base:9.2f} {new:8.2f} {base / new:7.2f}x", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "decode"
    default = ([7, 14, 28, 56, 72, 112, 144, 224, 288, 336, 448] if mode == "decode"
               else [1024, 2048, 4096, 8192, 16384, 32768])
    run(mode, [int(v) for v in sys.argv[2:]] or default)
