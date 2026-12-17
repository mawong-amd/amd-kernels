# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Sweep of the tile of one shape per row count: the shipped tile (``config_for``) and a grid of 7-entry tiles (mt, wn,
wk, ng, s, depth, ring), graph replay over rotated weight copies (``benchmark_linear.timing``), min us per call; a tile
whose output differs from the shipped one by more than 4e-3 relative L2 is skipped. Prints the shipped tile and the five
fastest per row count.
Run: python3 benchmarks/gemm/bf16_skinny_common/sweep_tiles.py --shape 8192,1024 [--rows M ...]"""
import argparse
import itertools
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from benchmark_linear import timing  # noqa: E402

from amd_kernels.gemm.bf16_skinny_common import host  # noqa: E402

GRID = list(itertools.product((4, 5, 6, 7, 8), (4, 8), (1,), (1, 2), (1,), (4, 8), (3,)))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--shape", default="8192,1024")
    p.add_argument("--rows", type=int, nargs="*", default=[208, 224, 256, 288, 320, 336, 384, 416, 448, 512, 640, 768])
    a = p.parse_args()
    n, k = (int(v) for v in a.shape.split(","))
    torch.manual_seed(0)
    copies = max(2, math.ceil(768e6 / (n * k * 2)))
    wps = [host.pack_weight((torch.randn(n, k, device="cuda") * 0.02).bfloat16()) for _ in range(copies)]
    for m in a.rows:
        x = torch.randn(m, k, device="cuda").bfloat16()
        out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)

        def run(mt, cfg):
            mtiles = -(-m // (16 * mt))
            slab_floats, counters = host._geometry(n, k, mt, cfg, mtiles)
            slab = torch.empty(max(slab_floats, 1), dtype=torch.float32, device=x.device)
            cnt = torch.zeros(counters * 32, dtype=torch.int32, device=x.device)
            exe = host._kernel(n, k, mt, cfg)

            def calls():
                for wp in wps:
                    host._run(exe, x.data_ptr(), wp.data_ptr(), out.data_ptr(), slab.data_ptr(), cnt.data_ptr(), m,
                              mtiles, torch.cuda.current_stream())
            return timing(calls, copies)

        smt, scfg = host.config_for(n, k, host.m_tier(m))
        shipped = (smt,) + tuple(scfg)
        res = [(run(smt, tuple(scfg)), shipped)]
        ref = out.clone()
        for c in GRID:
            if c == shipped:
                continue
            try:
                t = run(c[0], c[1:])
            except Exception:  # noqa: BLE001 (a tile that does not compile)
                continue
            if ((out.float() - ref.float()).norm() / ref.float().norm()).item() <= 4e-3:
                res.append((t, c))
        res.sort()
        print(f"M {m} shipped {shipped} {res[[c for _, c in res].index(shipped)][0]:.2f} us; best "
              f"{[(round(t, 2), c) for t, c in res[:5]]}", flush=True)
