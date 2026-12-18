# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The row layout of w2's codes (``host.w2_shuffled_to_rows_``): exact, invertible, and every code where the layout says."""

import pytest
import torch
from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8 import host
from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8.reference import H, I


def _codes(n, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (n, H, I // 2), dtype=torch.uint8, generator=g)


def _rows_to_checkpoint(w2, n):
    """Row layout -> the checkpoint codes ``[n, H, I/2]``."""
    return torch.stack([host._w2v_from_rows(w2[e].reshape(-1)) for e in range(n)])


def _nibble(w, h, i):
    """Code of output row h, intermediate i in checkpoint codes ``[H, I/2]``."""
    b = int(w[h, i // 2])
    return (b >> 4) if i % 2 else (b & 15)


def test_rows_round_trip_and_placement():
    w = _codes(1, 0)[0]
    r = host._w2v_to_rows(w)
    assert r.numel() == w.numel()
    assert torch.equal(host._w2v_from_rows(r), w)
    g = torch.Generator().manual_seed(1)
    for h, i in zip(torch.randint(0, H, (4000,), generator=g).tolist(), torch.randint(0, I, (4000,), generator=g).tolist()):
        s, j = divmod(h, host.W2R_SLICE)
        byte = j // 2
        chunk, b = divmod(byte, 16)
        half, k = divmod(b, 8)
        half ^= (i >> host.W2R_SWAP_BIT) & 1
        off = (s * I + i) * (host.W2R_SLICE // 2) + chunk * 16 + half * 8 + k
        v = int(r[off])
        assert ((v >> 4) if j % 2 else (v & 15)) == _nibble(w, h, i), (h, i)


def test_shuffled_to_rows_in_place_is_exact():
    n = 3
    w = _codes(n, 2)
    shuffled = torch.stack([host._w2v_shuffle(w[e]) for e in range(n)]).view(n, H, I // 2)
    t = shuffled.clone()
    ptr = t.data_ptr()
    host.w2_shuffled_to_rows_(t)
    assert t.data_ptr() == ptr and t.shape == shuffled.shape
    assert torch.equal(_rows_to_checkpoint(t, n), w)
    for e in range(n):
        t[e] = host._w2v_shuffle(host._w2v_from_rows(t[e].reshape(-1))).view(H, I // 2)
    assert torch.equal(t, shuffled)


def test_shuffle_matches_aiter():
    aiter_shuffle = pytest.importorskip("aiter.ops.shuffle")
    n = 2
    w = _codes(n, 3)
    ref = aiter_shuffle.shuffle_weight_a16w4(w, 16, False).view(torch.uint8).reshape(n, -1)
    for e in range(n):
        assert torch.equal(host._w2v_shuffle(w[e]), ref[e])
        assert torch.equal(host._w2v_unshuffle(ref[e]), w[e])


def _gpu():
    from tests.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8 import workload

    workload.require_gfx950()
    return workload


def _layouts(wl, e, seed, dead=0.0, tokens=1):
    """The same experts shuffled and in the row layout, the latter re-laid in place through the family entry (as a
    serving stack does); ``dead``: the fraction of each expert's intermediate rows whose w1 row is zero."""
    from amd_kernels.moe import prepare_relu2_norm_expert_weights, relu2_norm_expert_weights

    w1, s1, w2, s2 = wl.make_experts(seed=seed, e=e)
    if dead:
        g = torch.Generator(device="cuda").manual_seed(seed + 1)
        w1[torch.rand((e, I), device="cuda", generator=g) < dead] = 0
    shuffled = relu2_norm_expert_weights(w1, s1, w2, s2, 8)
    w2r = shuffled.w2.clone()
    rows = prepare_relu2_norm_expert_weights(shuffled.w1, shuffled.w1_scale, w2r, shuffled.w2_scale, 8, shuffled=True,
                                             tokens=tokens, w2_rows=True)
    assert rows.w2_rows and rows.w2.data_ptr() == w2r.data_ptr() and not torch.equal(w2r, shuffled.w2)
    return shuffled, rows


def _both(wl, shuffled, rows, n, dist, e, seed):
    from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8 import mxfp4_experts

    ns = wl.make_norm_scale(e=e)
    x = torch.randn((n, H), device="cuda", generator=torch.Generator(device="cuda").manual_seed(seed)).bfloat16()
    ids, wt = wl.make_routes(n, dist, seed=seed, e=e)
    run = lambda w: mxfp4_experts(x, None, w, wt, ids, ns, wl.EPS)  # noqa: E731
    return run(shuffled), run(rows), lambda: run(rows)


@pytest.mark.parametrize("dist", ["skew", "uniform", "local"])
@pytest.mark.parametrize("n", [1, 7, 14, 21, 28, 40, 41, 56, 112, 200, 256, 300, 448, 2048, 6144])
def test_rows_equal_shuffled(n, dist):
    """Every launch in the row layout (fused up to 448 tokens with the skip up to 256, prefill above) gives the
    shuffled layout's outputs (same K order and operands; +-0 compare equal)."""
    wl = _gpu()
    shuffled, rows = _layouts(wl, wl.E, seed=11, tokens=n)
    a, b, _ = _both(wl, shuffled, rows, n, dist, wl.E, n)
    assert torch.equal(a.float(), b.float()), (a.float() - b.float()).abs().max()


@pytest.mark.parametrize("dist", ["skew", "uniform"])
@pytest.mark.parametrize("e", [41, 64])
@pytest.mark.parametrize("n", [300, 448])
def test_rows_equal_shuffled_beside_32_experts(n, e, dist):
    """Ring copies (32 + 9 slots) and TP4 + EP4 (64): 257-448 tokens take the fused launch with the activation ring."""
    wl = _gpu()
    assert not host._use_sorted_decode(n, e, torch.device("cuda"))
    shuffled, rows = _layouts(wl, e, seed=21, tokens=n)
    a, b, _ = _both(wl, shuffled, rows, n, dist, e, n + e)
    assert torch.equal(a.float(), b.float()), (a.float() - b.float()).abs().max()


@pytest.mark.parametrize("dist", ["skew", "uniform"])
@pytest.mark.parametrize("n", [1, 7, 21, 28, 41, 56, 112, 256])
def test_rows_skip_equal_shuffled(n, dist):
    """Most K rows of w2 dead in every block (their w1 rows are zero): the skip still gives the shuffled outputs."""
    wl = _gpu()
    shuffled, rows = _layouts(wl, wl.E, seed=12, dead=0.75, tokens=n)
    a, b, _ = _both(wl, shuffled, rows, n, dist, wl.E, n)
    assert torch.equal(a.float(), b.float()), (a.float() - b.float()).abs().max()


@pytest.mark.parametrize("n,e", [(28, 32), (300, 41)])
@torch.inference_mode()
def test_rows_graph_replay(n, e):
    """The row layout with the skip under CUDA graph capture replays the eager bits."""
    wl = _gpu()
    shuffled, rows = _layouts(wl, e, seed=31, dead=0.75, tokens=n)
    a, b, fn = _both(wl, shuffled, rows, n, "skew", e, n)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = fn()
    for _ in range(3):
        replayed.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(replayed, b) and torch.equal(a.float(), b.float())
