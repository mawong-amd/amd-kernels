# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The expert routing entry routes the Ergo shape to its package and declines other shapes, dtypes and row counts
(host metadata only)."""
from types import SimpleNamespace

import torch

import amd_kernels.moe as moe
from amd_kernels.moe.expert_routing_common import host


def meta(*shape, dtype=torch.bfloat16):
    return torch.empty(shape, dtype=dtype, device="meta")


def test_blocker():
    w, b = meta(256, 8192), meta(256, dtype=torch.float32)
    assert moe.expert_routing_blocker(meta(72, 8192), w, b, 8) is None
    assert moe.expert_routing_blocker(meta(16384, 8192), w, b, 8) is None
    assert "faster" in moe.expert_routing_blocker(meta(512, 8192), w, b, 8)
    assert "no kernel" in moe.expert_routing_blocker(meta(72, 7168), meta(256, 7168), b, 8)
    assert "no kernel" in moe.expert_routing_blocker(meta(72, 8192), w, b, 6)
    assert "fp32" in moe.expert_routing_blocker(meta(72, 8192), w, meta(256), 8)
    assert moe.expert_routing_shapes() == frozenset({(8192, 256, 8)})


def test_call_and_prepare(monkeypatch):
    calls = []
    pkg = SimpleNamespace(router_sigmoid_bias_top8_e256_h8192=lambda *a, **kw: calls.append((a, kw)) or "routing",
                          shuffle_weight=lambda w: "shuffled", shuffle_weight_=lambda w: "in place",
                          make_routing=lambda n, d: n)
    monkeypatch.setattr(host._ROUTES, "package", lambda key: pkg)
    w, b = meta(256, 8192), meta(256, dtype=torch.float32)
    assert moe.expert_routing(meta(7, 8192), w, b, 8, 2.828, expert_offset=32) == "routing"
    assert calls[-1][1] == {"expert_offset": 32}
    h = moe.prepare_expert_routing(w, b, 8, 2.828, expert_offset=64)
    assert h.weight == "shuffled" and moe.prepare_expert_routing(w, b, 8, in_place=True).weight == "in place"
    assert h(meta(7, 8192)) == "routing" and calls[-1][1] == {"expert_offset": 64, "out": None, "sort": True}
    h = moe.prepare_expert_routing(w, b, 8, 2.828, expert_offset=64, sort=False)
    assert h(meta(7, 8192)) == "routing" and calls[-1][1] == {"expert_offset": 64, "out": None, "sort": False}
    assert "no kernel" in moe.prepare_expert_routing(meta(384, 5120), meta(384, dtype=torch.float32), 6)
