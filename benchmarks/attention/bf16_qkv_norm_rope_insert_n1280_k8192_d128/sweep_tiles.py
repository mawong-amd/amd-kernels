# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Sweep of the tile (``host.CONFIGS``: mt, wn, wk, ng, s, depth, ring) per row count: graph replay over cold weight
copies (``benchmark_qkv_norm_rope_insert.timing``), min us per call. The grid is every tier's tile plus the search
around the tiles above 192 rows; a tile whose output differs from the shipped one by more than 4e-3 relative L2 is
skipped. Prints the shipped tile, the five fastest and every tier's tile.
Run: python3 benchmarks/attention/bf16_qkv_norm_rope_insert_n1280_k8192_d128/sweep_tiles.py [--global] [M ...]"""
import argparse
import itertools
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from benchmark_qkv_norm_rope_insert import timing  # noqa: E402

from amd_kernels.attention.bf16_qkv_norm_rope_insert_n1280_k8192_d128 import host  # noqa: E402

D, K = 128, 8192
SEARCH = itertools.product(range(4, 9), (4,), (1, 2, 4), (1,), (2, 4, 8), (4, 8), (3,))  # tiles above 192 rows
GRID = sorted({c for _, c in host.CONFIGS} | set(SEARCH))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("rows", type=int, nargs="*", default=[224, 288, 336, 384, 448, 512])
    p.add_argument("--global", dest="glob", action="store_true")
    a = p.parse_args()
    sliding = not a.glob
    torch.manual_seed(0)
    copies = math.ceil(800e6 / (1280 * K * 2))
    wps = [host.pack_weight((torch.randn(1280, K, device="cuda") * 0.02).bfloat16()) for _ in range(copies)]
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
    for m in a.rows:
        x = torch.randn(m, K, device="cuda").bfloat16()
        pos = torch.randint(0, 1 << 19, (m,), device="cuda")
        slots = torch.randperm(nb * bs, device="cuda")[:m]
        out = torch.empty(m, 1280, device="cuda", dtype=torch.bfloat16)

        def run(cfg):
            def fused():
                for wp in wps:
                    host._qkv_norm_rope_insert(x, wp, out, pos, slots, cs, qw, kw, 1e-12, kc, vc, one, one,
                                               sliding=sliding, cfg=cfg)
            return timing(fused, copies)[0]

        shipped = host.config_for(m)
        res = [(run(shipped), shipped)]
        ref = out.clone()
        for cfg in GRID:
            if cfg == shipped:
                continue
            try:
                t = run(cfg)
            except Exception:  # noqa: BLE001 (a tile that does not compile)
                continue
            if ((out.float() - ref.float()).norm() / ref.float().norm()).item() <= 4e-3:
                res.append((t, cfg))
        res.sort()
        tiers = {c for _, c in host.CONFIGS}
        print(f"M {m} shipped {shipped} {res[[c for _, c in res].index(shipped)][0]:.2f} us; best "
              f"{[(round(t, 2), c) for t, c in res[:5]]}; tiers {[(round(t, 2), c) for t, c in res if c in tiers]}",
              flush=True)
