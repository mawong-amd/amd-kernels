# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The ring placement in the sort launch (``ring_tables``) against ``reference.ring_slots``, and the experts on it
against expert parallelism over the 8 ranks."""
import pytest
import torch
from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8 import ExpertWeights, host, kernel as K, mxfp4_experts
from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8 import reference as ref

from .workload import EPS, make_activation, make_experts, require_gfx950

RANKS, BLOCK, GLOBAL = 8, 32, 256
LAYER = 5


def routes(n, dist, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.zeros(GLOBAL, device="cuda")
    if dist == "skew":
        order = torch.randperm(GLOBAL, device="cuda", generator=g)
        logits[order] = -torch.log(torch.arange(1, GLOBAL + 1, device="cuda").float())
    gumbel = -torch.log(-torch.log(torch.rand((n, GLOBAL), device="cuda", generator=g).clamp_min(1e-20)))
    ids = (logits + gumbel).topk(8, dim=1).indices.int()
    if n >= 7:
        ids[-1] = -1  # a padding row, as the serving engine sends it
    return ids, torch.rand((n, 8), device="cuda", generator=g) * 2


def placement(hot, seed):
    """Per block ``hot`` copied experts (a mask) with distinct copy slots in ``[0, hot]`` (one spare)."""
    g = torch.Generator().manual_seed(seed)
    masks, slots = [], []
    for _ in range(RANKS):
        chosen = torch.randperm(BLOCK, generator=g)[:hot].tolist()
        where = torch.randperm(min(hot + 1, BLOCK), generator=g)[:hot].tolist()
        masks.append(sum(1 << i for i in chosen))
        s = [-1] * BLOCK
        for i, w in zip(chosen, where):
            s[i] = w
        slots.append(s)
    return masks, slots


def tables(masks, slots, rank, half, seed):
    """``rank``'s table: layer ``LAYER`` in ``half``, the other half random words, zero counts."""
    g = torch.Generator().manual_seed(seed)
    t = torch.randint(-2**31, 2**31 - 1, (K.T_WORDS,), dtype=torch.int64, generator=g).to(torch.int32)
    t[K.T_PHASE] = half
    t[K.T_COUNT:] = 0
    m0 = K.T_MASK + (half * K.RING_LAYERS + LAYER) * RANKS
    s0 = K.T_SLOT + (half * K.RING_LAYERS + LAYER) * BLOCK
    t[m0:m0 + RANKS] = torch.tensor(masks, dtype=torch.int64).to(torch.uint32).view(torch.int32)
    t[s0:s0 + BLOCK] = torch.tensor(slots[(rank - 1) % RANKS], dtype=torch.int32)
    return t.cuda()


@pytest.mark.parametrize("hot", [4, 8, 32])
@pytest.mark.parametrize("dist", ["uniform", "skew"])
@pytest.mark.parametrize("n", [1, 7, 21, 28, 56, 128, 448])
@torch.inference_mode()
def test_sort_places_like_reference(n, dist, hot):
    """Every rank's local slots equal the reference plan in either table half (padding ids -1 map to -1); each rank
    counts the picked experts it runs, so the ranks' counts sum to the step's picks."""
    require_gfx950()
    ids, wt = routes(n, dist, seed=n * 7 + hot)
    masks, slots = placement(hot, seed=n + hot)
    picked = torch.zeros(GLOBAL, dtype=torch.int32)
    flat = ids.flatten().long().cpu()
    picked[flat[flat >= 0]] = 1
    total = torch.zeros(K.RING_LAYERS, GLOBAL, dtype=torch.int32)
    for rank in range(RANKS):
        half = rank % 2
        t = tables(masks, slots, rank, half, seed=rank)
        got = torch.empty_like(ids)
        host.moe_sort(ids, wt, 16, ne=BLOCK + min(hot + 1, BLOCK), expert_offset=BLOCK * rank, ring_tables=t,
                      ring_layer=LAYER, slots=got)
        want = ref.ring_slots(ids.cpu(), masks, slots[(rank - 1) % RANKS], rank)
        assert torch.equal(got.cpu(), want), rank
        ran = torch.zeros(GLOBAL, dtype=torch.int32)
        ran[flat[want.flatten() >= 0]] = 1
        counts = t[K.T_COUNT:].view(K.RING_LAYERS, GLOBAL).cpu()
        assert torch.equal(counts[LAYER], ran)
        total += counts
    assert torch.equal(total[LAYER], picked) and total.sum() == picked.sum()


@pytest.fixture(scope="module")
def ring_weights():
    """32 distinct experts; global expert g uses expert g % 32 and its own norm scale, so a pair on the wrong global
    expert changes the output."""
    require_gfx950()
    raw = make_experts(seed=11)
    g = torch.Generator(device="cuda").manual_seed(12)
    ns = torch.rand((GLOBAL, ref.H), device="cuda", generator=g) * 2 + 0.1
    return raw, ns


@pytest.mark.parametrize("n", [7, 28, 112, 224, 300, 336, 448, 1024])
@torch.inference_mode()
def test_experts_on_the_ring_sum_like_expert_parallelism(ring_weights, n):
    """The 8 ranks' outputs on the ring (H=8) sum to the expert-parallel sum; each rank's output equals the experts
    launch on the reference's local slots bit for bit, and above ``PREFILL_ABOVE`` tokens its expert-parallel output."""
    raw, ns = ring_weights
    hot = 8
    masks, slots = placement(hot, seed=n)
    xc, xs = make_activation(n, seed=n)
    ids, wt = routes(n, "skew", seed=n)
    ep = torch.zeros((n, ref.H), dtype=torch.float32, device="cuda")
    ring = torch.zeros_like(ep)
    local = torch.arange(BLOCK)
    w_ep = ExpertWeights.from_row_major(*raw)
    for rank in range(RANKS):
        prev = (rank - 1) % RANKS
        copy = [i for i in range(BLOCK) if slots[prev][i] >= 0]
        order = [0] * (hot + 1)
        for i in copy:
            order[slots[prev][i]] = i
        rows = torch.cat([local, torch.tensor(order)])
        w = ExpertWeights.from_row_major(*(r[rows.cuda()] for r in raw))
        own = ns[rank * BLOCK:(rank + 1) * BLOCK]
        ns_ring = torch.cat([own, ns[prev * BLOCK + torch.tensor(order, device="cuda")]]).contiguous()
        rank_ep = mxfp4_experts(xc, xs, w_ep, wt, ids, own.contiguous(), EPS, expert_offset=BLOCK * rank)
        ep += rank_ep.float()
        t = tables(masks, slots, rank, 0, seed=rank)
        out = mxfp4_experts(xc, xs, w, wt, ids, ns_ring, EPS, expert_offset=BLOCK * rank, ring_tables=t,
                            ring_layer=LAYER)
        if n > host.PREFILL_ABOVE:
            assert torch.equal(out, rank_ep)
            assert not t[K.T_COUNT:].any()
        else:
            want_ids = ref.ring_slots(ids.cpu(), masks, slots[prev], rank).cuda()
            assert torch.equal(out, mxfp4_experts(xc, xs, w, wt, want_ids, ns_ring, EPS))
        ring += out.float()
    cos = torch.nn.functional.cosine_similarity(ring.double().flatten(), ep.double().flatten(), dim=0).item()
    assert cos >= 0.99999
