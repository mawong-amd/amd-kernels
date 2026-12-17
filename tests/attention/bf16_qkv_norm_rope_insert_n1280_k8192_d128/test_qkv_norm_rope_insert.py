# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""``qkv_norm_rope_insert`` against its contract (``reference.py``) and the served chain (vLLM's bf16 GEMM,
``fused_qk_norm_rope`` and ``reshape_and_cache_flash``) at the decode row counts (k = 6 / 8 speculative steps, CUDA
graph padding rows), sliding (RoPE, bf16 cache) and global (no RoPE, e4m3 cache) layers; padded slot mappings and
skipped slots; cache bytes outside the written slots; graph replay with poisoned outputs; determinism; nothing
compiles after the warm-up."""


import pytest
import torch
from amd_kernels.attention.bf16_qkv_norm_rope_insert_n1280_k8192_d128 import (
    pack_weight,
    qkv_norm_rope_insert,
    qkv_norm_rope_insert_reference,
)

D = 128
ROWS = (1, 7, 9, 14, 16, 21, 28, 35, 56, 63, 72, 81, 96, 112, 128, 144, 160, 192, 224, 256, 288, 320, 384, 448, 480,
        512)
BS, NB = 32, 1024


def require_gfx950():
    if not torch.cuda.is_available() or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        pytest.skip("requires gfx950 with FlyDSL")


class Layer:
    def __init__(self, seed, sliding):
        g = torch.Generator(device="cuda").manual_seed(seed)
        self.sliding = sliding
        self.w = (torch.randn(1280, 8192, generator=g, device="cuda") * 0.02).bfloat16()
        self.wp = pack_weight(self.w)
        self.qw = torch.rand(D, generator=g, device="cuda") + 0.5
        self.kw = torch.rand(D, generator=g, device="cuda") + 0.5
        inv = 1.0 / (1e6 ** (torch.arange(0, D, 2, device="cuda", dtype=torch.float32) / D))
        fr = torch.outer(torch.arange(1 << 19, device="cuda", dtype=torch.float32), inv)
        self.cs = torch.cat([fr.cos(), fr.sin()], -1).contiguous()
        self.ks = torch.tensor(0.75, device="cuda")
        self.vs = torch.tensor(1.25, device="cuda")

    def cache(self):
        dt = torch.bfloat16 if self.sliding else torch.uint8
        kv = torch.randint(0, 120, (NB, 1, BS, 2 * D), device="cuda").to(dt)
        return kv

    def views(self, kv):
        k, v = kv.transpose(1, 2).split(D, dim=-1)
        if not self.sliding:
            k, v = k.view(torch.float8_e4m3fn), v.view(torch.float8_e4m3fn)
        return k, v

    def inputs(self, m, seed, nslots=None):
        g = torch.Generator(device="cuda").manual_seed(seed)
        x = (torch.randn(m, 8192, generator=g, device="cuda") * 2).bfloat16()
        pos = torch.randint(0, 1 << 19, (m,), generator=g, device="cuda")
        n = m if nslots is None else nslots
        slots = torch.randperm(NB * BS, generator=g, device="cuda")[:n]
        slots[1::5] = -1
        return x, pos, slots

    def run(self, x, pos, slots, kv, out=None):
        k, v = self.views(kv)
        out = torch.empty(x.shape[0], 1280, device="cuda", dtype=torch.bfloat16) if out is None else out
        return qkv_norm_rope_insert(x, self.wp, out, pos, slots, self.cs, self.qw, self.kw, 1e-12, k, v, self.ks,
                                    self.vs, sliding=self.sliding)

    def ref(self, x, pos, slots, kv):
        k, v = self.views(kv)
        return qkv_norm_rope_insert_reference(x, self.w, pos, slots, self.cs, self.qw, self.kw, 1e-12, k, v, self.ks,
                                              self.vs, self.sliding)


def check_close(out, ref):
    o, r = out.float(), ref.float()
    tol = r.abs() * 2.0**-7 + 1e-5 * r.abs().amax(1, keepdim=True)
    assert ((o - r).abs() > tol).float().mean().item() <= 1e-3
    cos = torch.nn.functional.cosine_similarity(o.view(-1, 10, D).double(), r.view(-1, 10, D).double(), dim=-1)
    assert cos.min().item() >= 0.99999


def check_cache(a, b, sliding):
    if sliding:
        x, y = a.float(), b.float()
        assert ((x - y).abs() > y.abs() * 2.0**-7).float().mean().item() <= 1e-3
    else:
        # one e4m3 step: the codes of equal-sign values differ by at most one
        x, y = a.view(torch.int8).int(), b.view(torch.int8).int()
        assert ((x - y).abs() > 1).sum().item() == 0
        assert (a != b).float().mean().item() <= 1e-3


@pytest.fixture(scope="module", params=[True, False], ids=["sliding", "global"])
def layer(request):
    require_gfx950()
    return Layer(1 if request.param else 2, request.param)


@pytest.mark.parametrize("m", ROWS)
def test_contract(layer, m):
    x, pos, slots = layer.inputs(m, m)
    kv = layer.cache()
    kv_ref = kv.clone()
    out = layer.run(x, pos, slots, kv)
    torch.cuda.synchronize()
    ref = layer.ref(x, pos, slots, kv_ref)
    check_close(out, ref)
    check_cache(kv, kv_ref, layer.sliding)
    kv2 = kv.clone()
    out2 = layer.run(x, pos, slots, kv2)
    assert torch.equal(out, out2) and torch.equal(kv, kv2)


@pytest.mark.parametrize("m,nslots", [(16, 9), (72, 70), (288, 283), (7, 0)])
def test_padded_slots(layer, m, nslots):
    x, pos, slots = layer.inputs(m, m + 3, nslots)
    kv = layer.cache()
    kv_ref = kv.clone()
    out = layer.run(x, pos, slots, kv)
    ref = layer.ref(x, pos, slots, kv_ref)
    check_close(out, ref)
    check_cache(kv, kv_ref, layer.sliding)


@pytest.mark.parametrize("m", (7, 56, 144, 288))
def test_served_chain(layer, m):
    """The served chain's GEMM rounds differently (its split-K / tile sums), so both are held against the contract:
    this kernel is no farther from the reference than the chain, and the two agree to cosine 0.9999 per head."""
    pytest.importorskip("vllm")
    import os

    os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    x, pos, slots = layer.inputs(m, m + 11)
    kv = layer.cache()
    kv_chain = kv.clone()
    kv_ref = kv.clone()
    out = layer.run(x, pos, slots, kv)
    ref = layer.ref(x, pos, slots, kv_ref)
    qkv = rocm_unquantized_gemm_impl(x, layer.w, None)
    torch.ops._C.fused_qk_norm_rope(qkv, 8, 1, 1, D, 1e-12, layer.qw, layer.kw,
                                    layer.cs if layer.sliding else None, False, pos if layer.sliding else None)
    k, v = layer.views(kv_chain)
    torch.ops._C_cache_ops.reshape_and_cache_flash(qkv[:, 1024:1152].view(m, 1, D), qkv[:, 1152:].view(m, 1, D),
                                                   k, v, slots, "auto" if layer.sliding else "fp8", layer.ks,
                                                   layer.vs)
    torch.cuda.synchronize()
    err = (out.float() - ref.float()).abs().mean().item()
    err_chain = (qkv.float() - ref.float()).abs().mean().item()
    assert err <= err_chain * 1.05 + 1e-6, (err, err_chain)
    cos = torch.nn.functional.cosine_similarity(out.float().view(-1, 10, D).double(),
                                                qkv.float().view(-1, 10, D).double(), dim=-1)
    assert cos.min().item() >= 0.9999
    if layer.sliding:
        a, b = kv.float(), kv_chain.float()
    else:
        a, b = kv.view(torch.float8_e4m3fn).float(), kv_chain.view(torch.float8_e4m3fn).float()
    assert torch.nn.functional.cosine_similarity(a.flatten().double(), b.flatten().double(), dim=0).item() >= 0.9999


def test_graph_replay(layer):
    sizes = (7, 72, 288)
    kv = layer.cache()
    bufs = {m: layer.inputs(m, 100 + m) + (torch.empty(m, 1280, device="cuda", dtype=torch.bfloat16),) for m in sizes}
    for m in sizes:
        x, pos, slots, out = bufs[m]
        layer.run(x, pos, slots, kv, out)
    graphs = {}
    for m in sizes:
        g = torch.cuda.CUDAGraph()
        x, pos, slots, out = bufs[m]
        with torch.cuda.graph(g):
            layer.run(x, pos, slots, kv, out)
        graphs[m] = g
    for it in range(3):
        for m in sizes:
            x, pos, slots, out = bufs[m]
            nx, npos, nslots = layer.inputs(m, 1000 * it + m)
            x.copy_(nx)
            pos.copy_(npos)
            slots.copy_(nslots)
            kv_ref = kv.clone()
            ref = layer.ref(x, pos, slots, kv_ref)
            out.fill_(float("nan"))
            graphs[m].replay()
            torch.cuda.synchronize()
            check_close(out, ref)
            check_cache(kv, kv_ref, layer.sliding)


def test_warmup_no_compile_after():
    require_gfx950()
    from amd_kernels import warm_up
    from flydsl.compiler.jit_function import MlirCompiler

    lay = Layer(3, True)
    kv = lay.cache()
    warm_up.set_auto(True)
    try:
        x, pos, slots = lay.inputs(7, 1)
        lay.run(x, pos, slots, kv)
        orig = MlirCompiler.compile

        def unexpected(*a, **kw):
            raise AssertionError("compile after warm-up")

        MlirCompiler.compile = unexpected
        try:
            for m in ROWS:
                x, pos, slots = lay.inputs(m, m)
                lay.run(x, pos, slots, kv)
            torch.cuda.synchronize()
        finally:
            MlirCompiler.compile = orig
    finally:
        warm_up.set_auto(False)
