# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Tensor-parallel routed experts of decode steps (1-64 tokens; entry ``relu2_norm_tensor_parallel``) in two launches:
the deterministic sort of the routes over all 256 experts (``kernel.compile_sort_tp``), then GEMM1, GEMM2 and the
combine with every exchange inside (``kernel.compile_tp_fused``). Every rank of the group holds every expert's W1
columns ``r I / tp ..`` and W2 rows ``r H / tp ..`` (``ExpertWeights``-style views of the per-rank tensors vLLM's
tensor-parallel experts hold) and ends with the whole output rows. One ``TensorParallelExperts`` per process serves
every layer (a collective to create)."""

import struct

import torch
import torch.distributed as dist

import flydsl.compiler as flyc

from amd_kernels.common import hip_runtime as ops
from amd_kernels.common.tensor_shim import _run_compiled

from .kernel import (H, I, LOC_ERR, LOC_PEER, LOC_WORDS, TOPK, TP_BM, TP_CTL, TP_E, TP_ERRW, TP_MAX_TOKENS, TP_POOL, compile_sort_tp,
                     compile_tp_fused, max_blocks)

MIN_TOKENS = 1
MAX_TOKENS = TP_MAX_TOKENS
PEER_ERROR = 1 << 16  # ``errors``: a rank of the group raised its sticky error in an earlier call
POLL_RING = 4  # ``poll_errors``: copies in flight (``lag`` < POLL_RING)


def _eps_bits(eps: float) -> int:
    return struct.unpack("<i", struct.pack("<f", eps))[0]


class TensorParallelExperts:
    """One rank's pool (intermediate rows, square-sum partials, landing rows) and control words, mapped on every rank
    of ``group``; scratch for one call at a time per device."""

    PEER_ERROR = PEER_ERROR

    def __init__(self, rank: int, world: int, group, device: torch.device):
        assert world in (4, 8)
        self.rank, self.world, self.device, self.group = rank, world, device, group
        ptr, handle = ops.allocate_buffer_and_handle(TP_POOL, device)
        with torch.cuda.device(device):
            ctl_ptr, ctl_handle = ops.allocate_shared_buffer_and_handle(TP_CTL)
        peers = ops.exchange_handles((handle, ctl_handle), rank, world, group)
        with torch.cuda.device(device):
            pools = [ptr if r == rank else ops.open_mem_handle(h) for r, (h, _) in enumerate(peers)]
            ctls = [ctl_ptr if r == rank else ops.open_mem_handle(h) for r, (_, h) in enumerate(peers)]
        self.pool_addrs = pools + [0] * (8 - world)
        self.ctl_addrs = ctls + [0] * (8 - world)
        self._ctl = ctl_ptr
        nb = max_blocks(MAX_TOKENS, TP_BM, TP_E)
        self.ids = torch.empty(nb * TP_BM, dtype=torch.int32, device=device)
        self.wts = torch.empty(nb * TP_BM, dtype=torch.float32, device=device)
        self.eids = torch.empty(nb, dtype=torch.int32, device=device)
        self.nv = torch.empty(1, dtype=torch.int32, device=device)
        self.slots = torch.empty(MAX_TOKENS * TOPK * (H // world), dtype=torch.bfloat16, device=device)
        self._dummy = torch.zeros(8, dtype=torch.bfloat16, device=device)
        # this rank's call epoch, sticky error and last-arriver counts (``kernel.LOC_*``)
        self.loc = torch.zeros(LOC_WORDS, dtype=torch.int32, device=device)
        # ``poll_errors``: a ring of asynchronous copies of the words LOC_ERR .. LOC_PEER
        self._err_host = torch.zeros((POLL_RING, LOC_PEER - LOC_ERR + 1), dtype=torch.int32).pin_memory()
        self._err_events = [torch.cuda.Event() for _ in range(POLL_RING)]
        self._polls = 0
        self.poll_stalls = 0  # ``poll_errors`` calls with a ``lag`` that waited for their copy
        self._compile_only = False
        torch.cuda.synchronize(device)
        dist.barrier(group=group)

    def clear_errors(self) -> None:
        """A collective: clears the sticky errors (this rank's, the peers' raised ones) once the host handled them
        (the readiness words carry the call's epoch, so a failed call leaves nothing else behind)."""
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)
        self.loc[LOC_ERR] = 0
        self.loc[LOC_PEER] = 0
        ops.memset(self._ctl + TP_ERRW, 0, 4 * self.world, self.device)
        self._polls = 0
        dist.barrier(group=self.group)

    def poll_errors(self, lag: int = 0) -> int:
        """``errors`` for polling every step: starts an asynchronous copy of the words on the current stream and
        returns what the copy started ``lag`` calls earlier read (0 before there was one), waiting for it if it has not
        landed (``poll_stalls`` counts those waits): ``lag`` 0 is the state as of now (a host sync); a ``lag`` the host
        never runs that far ahead of the GPU costs no wait. Called at the same points of every rank's stream with the
        same ``lag``s, every rank reads the same call's state: ``PEER_ERROR`` is set on every rank at the same call.
        Does nothing while a graph is captured (graph replays never reach the host, so a caller polls between them)."""
        assert 0 <= lag < POLL_RING
        if torch.cuda.is_current_stream_capturing():
            return 0
        n, self._polls = self._polls, self._polls + 1
        self._err_host[n % POLL_RING].copy_(self.loc[LOC_ERR:LOC_PEER + 1], non_blocking=True)
        self._err_events[n % POLL_RING].record()
        if n < lag:
            return 0
        done = self._err_events[(n - lag) % POLL_RING]
        if lag and not done.query():
            self.poll_stalls += 1
        done.synchronize()
        words = self._err_host[(n - lag) % POLL_RING]
        return self._fold(int(words[0]), int(words[-1]))

    def errors(self) -> int:
        """Non-zero once any rank of the group set its sticky error since the last ``clear_errors`` (a wait past its
        deadline, or routing hashes that differed between ranks): this rank's count, plus ``PEER_ERROR`` from the call
        after the one at whose end a rank (this one included) raised its own. 0 when healthy. Host sync."""
        return self._fold(int(self.loc[LOC_ERR].item()), int(self.loc[LOC_PEER].item()))

    @staticmethod
    def _fold(own: int, peer: int) -> int:
        return own + (PEER_ERROR if peer else 0)

    def __call__(self, x_codes, x_scales, w1, w1_scale, w2, w2_scale, topk_weights, topk_ids, norm_scale, eps, *,
                 shared=None, shared_scale=None, out=None):
        """The whole routed output rows ``[m, 8192]`` bf16 of this step's ``m`` tokens on every rank (each route
        normalized with its expert's scale and weighted, summed over the top-8), plus with ``shared`` the shared
        expert's normed rows (``shared``: this rank's columns ``[m, 8192 / tp]`` bf16, ``shared_scale`` fp32 [8192]).
        ``x_codes`` / ``x_scales``: MXFP8 rows ``[m, 8192]`` / ``[m, 256]``; ``w1`` ``[256, 4096 / tp, 4096]`` and
        ``w2`` ``[256, 8192 / tp, 2048]`` packed FP4 with their e8m0 scales, in AITER's shuffled layouts per rank;
        ``topk_ids`` ``[m, 8]`` int32 global ids (identical on every rank), ``topk_weights`` fp32; ``norm_scale`` fp32
        ``[256, 8192]``. Every rank calls it with the same ``m``."""
        m = x_codes.shape[0]
        assert MIN_TOKENS <= m <= MAX_TOKENS and topk_ids.shape == (m, TOPK)
        tp = self.world
        assert w1.shape[0] == TP_E and w1.shape[1] * tp == I and w2.shape[1] * tp == H
        if out is None:
            out = torch.empty((m, H), dtype=torch.bfloat16, device=x_codes.device)
        stream = torch.cuda.current_stream()
        tid = topk_ids.contiguous().view(-1)
        tw = topk_weights.contiguous().float().view(-1)
        has_shared = shared is not None
        sh = shared.contiguous().view(-1) if has_shared else self._dummy
        shs = shared_scale.contiguous().view(-1) if has_shared else self._dummy
        nmb = max_blocks(m, TP_BM, TP_E)
        u8 = torch.uint8
        launches = (
            (compile_sort_tp(max_tokens=MAX_TOKENS, peers=tp, shared=has_shared),
             (tid, tw, self.ids, self.wts, self.eids, self.nv, sh, m, self.rank, *self.pool_addrs, *self.ctl_addrs,
              stream)),
            (compile_tp_fused(peers=tp, shared=has_shared),
             (x_codes.view(u8).view(-1), x_scales.view(u8).view(-1), w1.view(u8).view(-1),
              w1_scale.view(u8).view(-1), w2.view(u8).view(-1), w2_scale.view(u8).view(-1), self.slots, sh, shs,
              out.view(-1), tid, tw, norm_scale.contiguous().view(-1), self.ids, self.wts, self.eids, self.nv,
              self.loc, m, nmb, _eps_bits(eps), self.rank, *self.pool_addrs, *self.ctl_addrs, stream)),
        )
        if self._compile_only:  # warm_up: compile, launch nothing
            for exe, args in launches:
                if getattr(exe, "_cf", None) is None:
                    exe._cf = flyc.compile(exe, *args, compile_only=True)
            return out
        for exe, args in launches:
            _run_compiled(exe, *args)
        return out

    def warm_up(self, w1, w1_scale, w2, w2_scale, norm_scale, shared_scale=None) -> None:
        """A collective before graph capture: compiles both launches (with and without the shared term) without
        launching them, so no rank's compile time runs against its peers' deadlines; then, after a barrier, one call
        nobody routes per variant, and raises if it set any rank's error."""
        dev = self.device
        ids = torch.full((1, TOPK), -1, dtype=torch.int32, device=dev)
        tw = torch.zeros((1, TOPK), dtype=torch.float32, device=dev)
        codes = torch.zeros((1, H), dtype=torch.uint8, device=dev)
        scales = torch.full((1, H // 32), 127, dtype=torch.uint8, device=dev)
        sh = torch.zeros((1, H // self.world), dtype=torch.bfloat16, device=dev)
        variants = [{}] + ([dict(shared=sh, shared_scale=shared_scale)] if shared_scale is not None else [])
        for launch in (False, True):
            if launch:
                torch.cuda.synchronize(dev)
                dist.barrier(group=self.group)
            self._compile_only = not launch
            try:
                for kw in variants:
                    self(codes, scales, w1, w1_scale, w2, w2_scale, tw, ids, norm_scale, 1e-6, **kw)
            finally:
                self._compile_only = False
        torch.cuda.synchronize(dev)
        dist.barrier(group=self.group)
        if err := self.errors():
            raise RuntimeError(f"TensorParallelExperts.warm_up: rank {self.rank} error word {err}")
