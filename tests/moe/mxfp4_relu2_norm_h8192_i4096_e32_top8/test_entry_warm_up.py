# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The entry (``amd_kernels.warm_up``) compiles every tier on its first call, also when that call passes ``out`` (as
vLLM does); calls at other row counts compile nothing and match the call without ``out``."""
import json
import os
import subprocess
import sys

import pytest
import torch


def scenario():
    from flydsl.compiler.jit_function import MlirCompiler
    from amd_kernels import warm_up
    from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8 import ExpertWeights, mxfp4_experts
    from tests.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8 import workload as wl

    warm_up.set_auto(True)
    late, original = [], MlirCompiler.compile

    def spy(*a, **k):
        if warm_up._current.get() is not None and not warm_up._in_warm_up.get():
            late.append(1)
        return original(*a, **k)

    MlirCompiler.compile = spy
    w = ExpertWeights.from_row_major(*wl.make_experts())
    ns = wl.make_norm_scale()
    bad, mismatch = [], []
    for n in (37, 1, 8, 128, 448, 1024, 2048, 5000, 32768):
        x = torch.randn((n, 8192), device="cuda").bfloat16()
        ids, tw = wl.make_routes(n, seed=n)
        out = torch.empty_like(x)
        before = len(late)
        mxfp4_experts(x, None, w, tw, ids, ns, wl.EPS, out=out)
        if len(late) > before:
            bad.append(n)
        if not torch.equal(out, mxfp4_experts(x, None, w, tw, ids, ns, wl.EPS)):
            mismatch.append(n)
    # w2 in the row layout is a mode of its own: its first call warms its tiers (the skip up to 256 tokens)
    wr = ExpertWeights.from_row_major(*wl.make_experts(seed=1), w2_rows=True)
    for n in (37, 300, 2048):
        x = torch.randn((n, 8192), device="cuda").bfloat16()
        ids, tw = wl.make_routes(n, seed=n + 50)
        out = torch.empty_like(x)
        before = len(late)
        mxfp4_experts(x, None, wr, tw, ids, ns, wl.EPS, out=out)
        if len(late) > before:
            bad.append(10000 + n)
        if not torch.equal(out, mxfp4_experts(x, None, wr, tw, ids, ns, wl.EPS)):
            mismatch.append(10000 + n)
    # return_slots=True warms up only decode tiers (<= MAX_TOKENS) and never hits the prefill assert
    for n in (37, 448):
        x = torch.randn((n, 8192), device="cuda").bfloat16()
        ids, tw = wl.make_routes(n, seed=n + 100)
        before = len(late)
        slots = mxfp4_experts(x, None, w, tw, ids, ns, wl.EPS, return_slots=True)
        if len(late) > before:
            bad.append(-n)
        if slots.shape != (n, 8, 8192):
            mismatch.append(-n)
    torch.cuda.synchronize()
    return {"late": bad, "mismatch": mismatch, "reported": warm_up.late_compiles(), "warmed": len(warm_up.warmed())}


def test_first_call_with_out_warms_up(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    proc = subprocess.run([sys.executable, "-m", __name__], capture_output=True, text=True, timeout=1800,
                          env={**os.environ, "FLYDSL_RUNTIME_CACHE_DIR": str(tmp_path / "flydsl")})
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result["late"] == [] and result["mismatch"] == [] and result["reported"] == 0, result
    assert result["warmed"] == 3, result  # bf16 rows, return_slots, w2 in the row layout


if __name__ == "__main__":
    print(json.dumps(scenario()))
