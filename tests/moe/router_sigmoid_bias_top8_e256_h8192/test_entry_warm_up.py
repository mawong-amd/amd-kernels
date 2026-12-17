# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The entry warms every row tier of a mode (with or without the expert sort) on its first call in that mode; any
other row count compiles nothing."""
import json
import os
import subprocess
import sys

import pytest
import torch


def scenario():
    from flydsl.compiler.jit_function import MlirCompiler
    from amd_kernels import warm_up
    from amd_kernels.moe.router_sigmoid_bias_top8_e256_h8192 import router_sigmoid_bias_top8_e256_h8192, shuffle_weight
    warm_up.set_auto(True)
    late, original = [], MlirCompiler.compile

    def spy(*a, **k):
        if warm_up._current.get() is not None and not warm_up._in_warm_up.get():
            late.append(1)
        return original(*a, **k)

    MlirCompiler.compile = spy
    w = shuffle_weight(torch.zeros(256, 8192, dtype=torch.bfloat16, device="cuda"))
    bias = torch.zeros(256, device="cuda")
    bad = []
    for sort in (True, False):
        for m in (7, 1, 14, 28, 56, 72, 112, 144, 224, 250, 257, 260, 288, 289, 336, 448, 449, 700, 1024, 1025, 4096,
                  16384):
            before = len(late)
            router_sigmoid_bias_top8_e256_h8192(torch.randn(m, 8192, dtype=torch.bfloat16, device="cuda"), w, bias,
                                                2.828, expert_offset=64, sort=sort)
            if len(late) > before:
                bad.append((m, sort))
    torch.cuda.synchronize()
    return {"late": bad, "reported": warm_up.late_compiles(), "warmed": len(warm_up.warmed())}


def test_first_call_warm_up_compiles_every_variant(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    proc = subprocess.run([sys.executable, "-m", __name__], capture_output=True, text=True, timeout=3600,
                          env={**os.environ, "FLYDSL_RUNTIME_CACHE_DIR": str(tmp_path / "flydsl")})
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result["late"] == [] and result["reported"] == 0 and result["warmed"] == 2, result


if __name__ == "__main__":
    print(json.dumps(scenario()))
