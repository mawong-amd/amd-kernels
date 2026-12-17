# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""``tp.TensorParallelExperts`` on 8 (4) GPUs: every rank's output rows equal ``reference.experts_reference`` over the
whole experts (cosine >= 0.99999 over the output, each row >= 0.9999), plus the shared expert's normed rows when given,
and are bit for bit the same on every rank; two runs, consecutive calls over two weight sets and row counts, and a CUDA
graph replay with new inputs are bitwise identical to the eager run; thousands of consecutive calls over alternating
inputs and weights, with one rank delayed now and then and no collective between calls, each equal their first run;
a rank-divergent routing (different blocks, or the same blocks with routes in other slots) returns and sets the error,
which every rank reports after its next call (also through ``poll_errors``), and the call after clearing it passes; an
error set on one rank between calls is recorded as the group's on every rank at the same call, and ``poll_errors``
reads it at the same poll on every rank, with no call waiting; while one rank skips a call, every other rank's call
returns within one deadline and its next call at once, and after the skipped rank catches up and the host clears the
error a clean call passes. The family entry builds and warms up the object without an error and refuses what it has no
kernel for. Skipped with fewer GPUs than the world."""

import time

import pytest
import torch
import torch.distributed as dist
from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8 import reference as ref
from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8.kernel import LOC_ERR
from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8.tp import PEER_ERROR, TensorParallelExperts
from tests.multi_gpu import run_on_gpus

from .test_tp_gemm1 import _shuffled

H, I, TOPK, E = ref.H, ref.I, ref.TOPK, 256
EPS = 1e-12


def _experts(seed, dev):
    """Every expert, row-major (the same on every rank), with output magnitudes over 16x."""
    g = torch.Generator(device=dev).manual_seed(seed)

    def rnd(lo, hi, shape):
        return torch.randint(lo, hi, shape, dtype=torch.uint8, device=dev, generator=g)

    spread = (torch.arange(E, device=dev, dtype=torch.uint8) % 5).view(E, 1, 1)
    return (rnd(0, 256, (E, I, H // 2)), rnd(115, 121, (E, I, H // 32)), rnd(0, 256, (E, H, I // 2)),
            rnd(113, 119, (E, H, I // 32)) + spread)


def _rank_slices(full, rank, world):
    """The rank's W1 columns and W2 rows of every expert in AITER's a16w4 layouts, as vLLM's TP experts hold them."""
    w1, w1s, w2, w2s = full
    c1, c2 = I // world, H // world
    a = _shuffled(w1[:, rank * c1:(rank + 1) * c1].contiguous(), w1s[:, rank * c1:(rank + 1) * c1].contiguous())
    b = _shuffled(w2[:, rank * c2:(rank + 1) * c2].contiguous(), w2s[:, rank * c2:(rank + 1) * c2].contiguous())
    return (*a, *b)


def _routes(n, seed, dev, pool=E):
    """8 distinct experts per token among the first ``pool`` (the same on every rank; ``pool`` 0: every route its own
    expert), weights in [0, 2)."""
    g = torch.Generator(device=dev).manual_seed(seed)
    if pool == 0:
        ids = torch.randperm(E, device=dev, generator=g)[:n * TOPK].view(n, TOPK).int()
    else:
        ids = torch.rand((n, pool), device=dev, generator=g).topk(TOPK, dim=1).indices.int()
    return ids, torch.rand((n, TOPK), device=dev, generator=g) * 2


def _tokens(n, seed, dev):
    g = torch.Generator(device=dev).manual_seed(seed)
    q, s = ref.quantize_mxfp8(torch.randn((n, H), device=dev, generator=g))
    return q.view(torch.uint8), s


def _shared(n, seed, dev):
    g = torch.Generator(device=dev).manual_seed(seed)
    return torch.randn((n, H), device=dev, generator=g).bfloat16()


def _want(codes, scales, full, tw, ids, ns, shared, sscale):
    out = ref.experts_reference(codes.view(torch.float8_e4m3fn), scales, *full, tw, ids, ns, EPS)
    if shared is None:
        return out
    sf = shared.float()
    term = (sf / torch.sqrt(sf.square().mean(-1, keepdim=True) + EPS) * sscale).bfloat16()
    return (out.float() + term.float()).bfloat16()


def _cos(a, b):
    return (torch.nn.functional.cosine_similarity(a.double().flatten(), b.double().flatten(), dim=0).item(),
            torch.nn.functional.cosine_similarity(a.double(), b.double(), dim=1).min().item())


def _same_on_every_rank(out):
    got = [torch.empty_like(out.cpu()) for _ in range(dist.get_world_size())]
    dist.all_gather(got, out.cpu())
    return all(torch.equal(got[0], x) for x in got)


def worker(rank, errors, cases, graph_rows, calls):
    world = dist.get_world_size()
    dev = torch.device("cuda", torch.cuda.current_device())
    fulls = [_experts(11, dev), _experts(12, dev)]
    slices = [_rank_slices(f, rank, world) for f in fulls]
    g = torch.Generator(device=dev).manual_seed(4242)
    ns = torch.rand((E, H), device=dev, generator=g) * 2 + 0.1
    sscale = torch.rand(H, device=dev, generator=g) + 0.5
    c2 = H // world
    tp = TensorParallelExperts(rank, world, dist.group.WORLD, dev)
    tp.warm_up(*slices[0], ns, shared_scale=sscale)
    for ci, (n, pool, with_shared, layer) in enumerate(cases):
        tag = f"rank {rank} case {ci} n {n} pool {pool} shared {with_shared} layer {layer}"
        codes, scales = _tokens(n, 100 + ci, dev)
        ids, tw = _routes(n, 200 + ci, dev, pool)
        shared = _shared(n, 300 + ci, dev) if with_shared else None
        kw = dict(shared=shared[:, rank * c2:(rank + 1) * c2].contiguous(), shared_scale=sscale) if with_shared else {}
        out = tp(codes, scales, *slices[layer], tw, ids, ns, EPS, **kw).clone()
        other = tp(*_tokens(n, 900 + ci, dev), *slices[1 - layer], tw, ids, ns, EPS, **kw)  # noqa: F841
        again = tp(codes, scales, *slices[layer], tw, ids, ns, EPS, **kw)
        torch.cuda.synchronize()
        if not torch.equal(out, again):
            errors.append(f"{tag}: runs differ")
        if not _same_on_every_rank(out):
            errors.append(f"{tag}: ranks differ")
        want = _want(codes, scales, fulls[layer], tw, ids, ns, shared, sscale)
        cos, row = _cos(out, want)
        if not (cos >= 0.99999 and row >= 0.9999) or torch.isnan(out.float()).any():
            errors.append(f"{tag}: cosine {cos:.7f}, worst row {row:.6f}")
    if tp.errors():
        errors.append(f"rank {rank}: error set {tp.errors()} on clean calls")
    for n in graph_rows:
        codes, scales = _tokens(n, 5, dev)
        ids, tw = _routes(n, 6, dev)
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            gout = tp(codes, scales, *slices[0], tw, ids, ns, EPS)
        for seed in (1, 2, 3):
            nc, nsc = _tokens(n, 40 + seed, dev)
            nids, ntw = _routes(n, 50 + seed, dev)
            codes.copy_(nc)
            scales.copy_(nsc)
            ids.copy_(nids)
            tw.copy_(ntw)
            gr.replay()
            torch.cuda.synchronize()
            eager = tp(codes, scales, *slices[0], tw, ids, ns, EPS)
            torch.cuda.synchronize()
            if not torch.equal(gout, eager):
                errors.append(f"rank {rank}: graph of {n} rows, replay {seed} differs from eager")
    # consecutive calls: alternating inputs, weights and row counts, rank 0 delayed now and then, no collective
    # between the calls; every call equals its first run (a stale line or an early pass shows as a difference)
    combos = []
    for n, layer in ((21, 0), (28, 1), (56, 0), (28, 0)):
        codes, scales = _tokens(n, 60 + n + layer, dev)
        ids, tw = _routes(n, 70 + n + layer, dev)
        out = torch.empty((n, H), dtype=torch.bfloat16, device=dev)
        combos.append((codes, scales, slices[layer], tw, ids, out))
    firsts = [tp(c, sc, *sl, tw, ids, ns, EPS).clone() for c, sc, sl, tw, ids, _ in combos]
    bad = torch.zeros((), dtype=torch.int32, device=dev)
    for i in range(calls):
        c, sc, sl, tw, ids, out = combos[i % len(combos)]
        if rank == 0 and i % 7 == 3:
            torch.cuda._sleep(20000 * (1 + i % 3))
        tp(c, sc, *sl, tw, ids, ns, EPS, out=out)
        bad += (out != firsts[i % len(combos)]).any().int()
    torch.cuda.synchronize()
    if bad.item() or tp.errors():
        errors.append(f"rank {rank}: {bad.item()} of {calls} consecutive calls differ, errors {tp.errors()}")
    # rank-divergent routing on the last rank: (a) a route moved to an unused expert (other blocks), (b) two routes
    # of a token swapped between slots (the same blocks). Every rank returns; the error is set somewhere (a), and on
    # every rank by the routing hash (b); after the next call every rank reports it (its own, or a peer's raised one),
    # also through poll_errors; after the host clears it the next clean call passes.
    codes, scales = _tokens(21, 7, dev)
    for kind in ("blocks", "slots"):
        ids, tw = _routes(21, 8, dev)
        if rank == world - 1:
            if kind == "blocks":
                used = set(ids.flatten().tolist())
                ids[3, 1] = next(e for e in range(E) if e not in used)
            else:
                ids[3, [1, 2]] = ids[3, [2, 1]]
        tp(codes, scales, *slices[0], tw, ids, ns, EPS)
        torch.cuda.synchronize()
        mine = tp.errors()
        seen = torch.tensor([int(mine > 0)])
        dist.all_reduce(seen)
        if seen.item() == 0 or (kind == "slots" and mine == 0):
            errors.append(f"rank {rank}: divergent routing ({kind}) set the error on {seen.item()} ranks, here {mine}")
        ids, tw = _routes(21, 9, dev)  # a clean call: its last workgroup sees the peers' raised errors
        tp(codes, scales, *slices[0], tw, ids, ns, EPS)
        torch.cuda.synchronize()
        group = tp.errors()
        if group == 0:
            errors.append(f"rank {rank}: divergent routing ({kind}) not reported here after the next call")
        polled = tp.poll_errors()
        if polled != group:
            errors.append(f"rank {rank}: poll_errors read {polled}, errors() {group}")
        tp.clear_errors()
        if tp.poll_errors():
            errors.append(f"rank {rank}: poll_errors still reports an error after clear_errors")
        ids, tw = _routes(21, 8, dev)
        out = tp(codes, scales, *slices[0], tw, ids, ns, EPS)
        torch.cuda.synchronize()
        cos, row = _cos(out, _want(codes, scales, fulls[0], tw, ids, ns, None, None))
        if not (cos >= 0.99999 and row >= 0.9999) or tp.errors():
            errors.append(f"rank {rank}: after ({kind}) cosine {cos:.7f}, worst row {row:.6f}, errors {tp.errors()}")
    # an error set on the last rank between calls: no rank records the group's error at the call that raises it, every
    # rank at the next one; poll_errors one poll back reads it a poll later on every rank; no call waits on a peer
    ids, tw = _routes(21, 8, dev)
    if rank == world - 1:
        tp.loc[LOC_ERR] = 1
    group, polled, slowest = [], [], 0.0
    for _ in range(3):
        t0 = time.monotonic()
        tp(codes, scales, *slices[0], tw, ids, ns, EPS)
        torch.cuda.synchronize()
        slowest = max(slowest, time.monotonic() - t0)
        group.append(bool(tp.errors() & PEER_ERROR))
        polled.append(bool(tp.poll_errors(lag=1) & PEER_ERROR))
    if group != [False, True, True] or polled != [False, False, True] or slowest > 0.5:
        errors.append(f"rank {rank}: error set between calls: group {group}, polled {polled}, slowest {slowest:.3f} s")
    tp.clear_errors()
    # the last rank skips two calls: every other rank's first call returns within one deadline (+1 s) with the error
    # set, its second at once; the last rank then runs both (the peers' words are ahead). Every rank records the
    # group's error at its second call, the timed-out ranks and the late one alike. The host clears the error and a
    # clean call passes on every rank
    took, group = [], []
    for late in (False, True):
        if late == (rank == world - 1):
            for _ in range(2):
                t0 = time.monotonic()
                tp(codes, scales, *slices[0], tw, ids, ns, EPS)
                torch.cuda.synchronize()
                took.append(time.monotonic() - t0)
                group.append(bool(tp.errors() & PEER_ERROR))
        dist.barrier()
    if group != [False, True] or (rank != world - 1 and (not tp.errors() or took[0] > 3.0 or took[1] > 0.1)):
        errors.append(f"rank {rank}: a peer skipped calls: group {group}, errors {tp.errors()}, calls took {took}")
    tp.clear_errors()
    out = tp(codes, scales, *slices[0], tw, ids, ns, EPS)
    torch.cuda.synchronize()
    cos, row = _cos(out, _want(codes, scales, fulls[0], tw, ids, ns, None, None))
    if not (cos >= 0.99999 and row >= 0.9999) or tp.errors():
        errors.append(f"rank {rank}: after the skipped calls cosine {cos:.7f}, worst row {row:.6f}, errors {tp.errors()}")


# (rows, expert pool, shared term, weight set): pool 8 puts every route of a token on experts 0-7 (multi-block
# experts), pool 0 gives every route its own expert (the most blocks)
CASES = [(1, E, False, 0), (7, E, True, 1), (16, 40, False, 0), (17, E, True, 0), (21, E, False, 1),
         (24, 64, True, 0), (28, E, False, 0), (32, 0, False, 1), (33, E, True, 1), (48, E, False, 0), (56, E, True, 1),
         (64, E, False, 0), (64, 8, True, 1), (64, 16, False, 0)]


def worker_entry(rank, errors):
    """The family entry builds the group's object, whose warm-up compiles without launching first and leaves no error;
    the blocker refuses a group size it has no kernel for and rows outside the measured ones."""
    from amd_kernels.moe import prepare_relu2_norm_tensor_parallel, relu2_norm_tensor_parallel_blocker

    world = dist.get_world_size()
    dev = torch.device("cuda", torch.cuda.current_device())
    kw = dict(hidden=H, inter=I, top_k=TOPK)
    tp = prepare_relu2_norm_tensor_parallel(rank, world, dist.group.WORLD, dev, **kw)
    if isinstance(tp, str):
        errors.append(f"rank {rank}: prepare refused: {tp}")
        return
    full = _experts(11, dev)
    g = torch.Generator(device=dev).manual_seed(4242)
    tp.warm_up(*_rank_slices(full, rank, world), torch.rand((E, H), device=dev, generator=g) + 0.1,
               shared_scale=torch.rand(H, device=dev, generator=g) + 0.5)
    if tp.errors() or tp.poll_errors():
        errors.append(f"rank {rank}: errors after warm_up {tp.errors()}")
    for bad in (dict(world=2), dict(rows=65), dict(rows=0)):
        w = bad.get("world", world)
        if relu2_norm_tensor_parallel_blocker(rank, w, dist.group.WORLD, dev, rows=bad.get("rows"), **kw) is None:
            errors.append(f"rank {rank}: blocker accepted {bad}")


def _need(world):
    if torch.cuda.device_count() < world:
        pytest.skip(f"needs {world} GPUs")


def test_tp8():
    _need(8)
    run_on_gpus(worker, CASES, [21, 28, 56], 10000, world=8, timeout=2400)


def test_tp4():
    _need(4)
    run_on_gpus(worker, CASES[::3] + [(64, E, True, 1)], [28], 2000, world=4, timeout=2400)


def test_entry_tp8():
    _need(8)
    run_on_gpus(worker_entry, world=8, timeout=1200)
