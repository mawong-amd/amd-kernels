# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The Ergo router against ``reference.py`` at the served row counts (decode M = 7 .. 448 and the CUDA-graph padding
rows, prefill micro-batches), repeated calls and CUDA-graph replay."""
import pytest
import torch

from amd_kernels.moe.router_sigmoid_bias_top8_e256_h8192 import (make_routing, quantize_mxfp8,
                                                                  router_reference, router_sigmoid_bias_top8_e256_h8192,
                                                                  shuffle_weight, sort_reference, sort_routes)
from amd_kernels.moe.router_sigmoid_bias_top8_e256_h8192.reference import sigmoid_reference, top8_margin, unshuffle_weight

SCALE = 2.828
DECODE = (1, 7, 14, 16, 28, 33, 56, 64, 72, 112, 144, 160, 224, 256, 257, 288, 289, 304, 336, 384, 447, 448)
PREFILL = (449, 1024, 1025, 2048, 4096, 16384)
TIE = 1e-5  # choices this close may swap order (or, at the 8th / 9th, membership) with the kernels' fp32 sums


def require_gfx950():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx950":
        pytest.skip("gfx950 only")


@pytest.fixture(scope="module")
def gate():
    require_gfx950()
    g = torch.Generator(device="cuda").manual_seed(0)
    w = (torch.randn(256, 8192, device="cuda", generator=g) * 0.02).bfloat16()
    bias = (torch.randn(256, device="cuda", generator=g) * 0.05).float()
    return w, shuffle_weight(w), bias


def make_x(n, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(n, 8192, device="cuda", generator=g).bfloat16()


def check(r, x, w, bias, eoff):
    rw, ri, lg = router_reference(x, w, bias, SCALE)
    choice = sigmoid_reference(lg) + bias
    # slot k holds the k-th choice up to the logit error; the set changes only across a near-tie at the 8th / 9th
    in_order = ((choice.gather(1, r.topk_ids.long()) - choice.gather(1, ri.long())).abs() < TIE).all(1)
    assert (in_order | (top8_margin(lg, bias) < TIE)).all()
    ki, ko = r.topk_ids.sort(1)
    si, so = ri.sort(1)
    same_set = (ki == si).all(1)
    rel = ((r.topk_weights.gather(1, ko) - rw.gather(1, so)).abs() / rw.gather(1, so).abs())[same_set]
    assert rel.numel() == 0 or rel.max().item() < 1e-6
    codes, scales = quantize_mxfp8(x)
    assert torch.equal(r.codes, codes) and torch.equal(r.scales, scales)
    ids, wts, eids, nv = sort_reference(r.topk_ids, r.topk_weights, r.block_m, expert_offset=eoff)
    v = nv.item()
    assert r.num_valid.item() == v
    assert torch.equal(r.ids[:v], ids[:v]) and torch.equal(r.weights[:v], wts[:v])
    assert torch.equal(r.block_experts[:v // r.block_m], eids[:v // r.block_m])


@pytest.mark.parametrize("n", DECODE + PREFILL)
def test_matches_reference(gate, n):
    w, ws, bias = gate
    for call, eoff in enumerate((0, 96, 224)):
        x = make_x(n, call)
        check(router_sigmoid_bias_top8_e256_h8192(x, ws, bias, SCALE, expert_offset=eoff), x, w, bias, eoff)


def test_rows_grow_and_shrink_in_a_tier(gate):
    """Calls of one row tier with different M reuse its workspace (the parity hand-off must hold)."""
    w, ws, bias = gate
    for i, n in enumerate((7, 14, 1, 16, 9, 16, 3, 290, 300, 289)):
        x = make_x(n, 10 + i)
        check(router_sigmoid_bias_top8_e256_h8192(x, ws, bias, SCALE, expert_offset=32), x, w, bias, 32)


@pytest.mark.parametrize("n", (7, 72, 288, 448, 2048))
def test_repeat_and_graph_replay(gate, n):
    w, ws, bias = gate
    x = make_x(n, 3)
    a = router_sigmoid_bias_top8_e256_h8192(x, ws, bias, SCALE, expert_offset=64)
    b = router_sigmoid_bias_top8_e256_h8192(x, ws, bias, SCALE, expert_offset=64)
    out = make_routing(n, x.device)
    xs = x.clone()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        router_sigmoid_bias_top8_e256_h8192(xs, ws, bias, SCALE, expert_offset=64, out=out)
    for seed in (4, 5, 3):
        xs.copy_(make_x(n, seed))
        g.replay()
        torch.cuda.synchronize()
        check(out, xs, w, bias, 64)
    v = a.num_valid.item()
    lim = {"ids": v, "weights": v, "block_experts": v // a.block_m}  # past the valid rows nothing is defined
    for f in ("topk_weights", "topk_ids", "ids", "weights", "block_experts", "num_valid", "codes", "scales"):
        k = lim.get(f)
        ta, tb, to = (getattr(r, f)[:k] if k is not None else getattr(r, f) for r in (a, b, out))
        assert torch.equal(ta, tb) and torch.equal(ta, to), f


def test_modes_alternate_in_a_tier(gate):
    """Calls of one decode tier with and without the sort, in either order: the sorting calls stay correct (each mode
    keeps its own hand-off words)."""
    w, ws, bias = gate
    for i, sort in enumerate((False, True, True, False, True, False, False, True)):
        x = make_x(40, 30 + i)
        r = router_sigmoid_bias_top8_e256_h8192(x, ws, bias, SCALE, expert_offset=32, sort=sort)
        if sort:
            check(r, x, w, bias, 32)


@pytest.mark.parametrize("n", DECODE + (1024, 2048))
def test_without_sort(gate, n):
    """``sort=False``: the same top-8 and MXFP8 rows bit for bit as with the sort and no sort outputs, eager and in a
    CUDA graph replayed on new rows."""
    w, ws, bias = gate
    x = make_x(n, 21)
    a = router_sigmoid_bias_top8_e256_h8192(x, ws, bias, SCALE, expert_offset=96)
    b = router_sigmoid_bias_top8_e256_h8192(x, ws, bias, SCALE, expert_offset=96, sort=False)
    assert b.ids is None and b.weights is None and b.block_experts is None and b.num_valid is None
    for f in ("topk_weights", "topk_ids", "codes", "scales"):
        assert torch.equal(getattr(a, f), getattr(b, f)), f
    out = make_routing(n, x.device, sort=False)
    xs = x.clone()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        router_sigmoid_bias_top8_e256_h8192(xs, ws, bias, SCALE, expert_offset=96, out=out, sort=False)
    for seed in (22, 23):
        xs.copy_(make_x(n, seed))
        g.replay()
        want = router_sigmoid_bias_top8_e256_h8192(xs, ws, bias, SCALE, expert_offset=96)
        torch.cuda.synchronize()
        for f in ("topk_weights", "topk_ids", "codes", "scales"):
            assert torch.equal(getattr(out, f), getattr(want, f)), (seed, f)


@pytest.mark.parametrize("n", (7, 288))
def test_prepared_routing_without_sort(gate, n):
    """The family entry's handle with ``sort=False`` (``prepare_expert_routing``): the package's top-8 and MXFP8 rows
    with the sort, bit for bit, eager and through ``make_out`` in a CUDA graph."""
    from amd_kernels.moe import prepare_expert_routing
    w, ws, bias = gate
    h = prepare_expert_routing(w, bias, 8, SCALE, expert_offset=96, sort=False)
    x = make_x(n, 41)
    r = h(x)
    want = router_sigmoid_bias_top8_e256_h8192(x, ws, bias, SCALE, expert_offset=96)
    assert r.ids is None and r.block_m is None
    out = h.make_out(n)
    xs = x.clone()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        h(xs, out=out)
    g.replay()
    torch.cuda.synchronize()
    for f in ("topk_weights", "topk_ids", "codes", "scales"):
        assert torch.equal(getattr(r, f), getattr(want, f)) and torch.equal(getattr(out, f), getattr(want, f)), f


@pytest.mark.parametrize("n", (1, 100, 2049, 32768))
def test_sort_alone(gate, n):
    g = torch.Generator(device="cuda").manual_seed(n)
    ids = torch.rand(n, 256, device="cuda", generator=g).topk(8, dim=1).indices.int()
    wts = torch.rand(n, 8, device="cuda", generator=g)
    for bm in (16, 32, 64):
        r = sort_routes(ids, wts, bm, expert_offset=160)
        e = sort_reference(ids, wts, bm, expert_offset=160)
        assert torch.equal(r.ids, e[0]) and torch.equal(r.weights, e[1]) and torch.equal(r.block_experts, e[2])
        assert torch.equal(r.num_valid, e[3])


def test_shuffle_is_a_permutation(gate):
    w, ws, _ = gate
    assert torch.equal(unshuffle_weight(ws), w)
