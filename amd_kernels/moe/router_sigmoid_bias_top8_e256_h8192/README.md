# Ergo MoE routing, E 256 x H 8192, sigmoid + correction bias + top-8, the local experts' sort and MXFP8 rows

## What it does
Everything one TP8 + EP8 rank's routed experts (`moe/mxfp4_relu2_norm_h8192_i4096_e32_top8`) take, from `x bf16 [n,
8192]` (n <= 32768), the bf16 gate `W [256, 8192]` (load-time `shuffle_weight` layout) and the fp32 correction bias:
the fp32 logits (bf16 MFMA), `s = sigmoid(logit)`, the 8 largest `s + bias` (slots by choice, equal choices by lower
id), weights `s * (scale / sum)` (`topk_weights fp32`, `topk_ids int32 [n, 8]`, global ids); the sort of the rank's 32
experts from `expert_offset` (`ids` token | slot << 24, `weights`, block experts, valid row count) in the experts' row
blocks (16 / 32 / 64 rows by n), routes in route order; the MXFP8 rows (e4m3 codes + e8m0 per 32 columns).
Contract: `reference.py` (ids equal outside choices within 1e-5, weights to 1e-6 relative, sort and MXFP8 bit for bit;
the experts' launches on these outputs give the bits of their own path). Deterministic, no atomics into outputs,
CUDA-graph safe, one call at a time per device (the workspaces).

n <= 448: one launch (`decode.py`: split-K GEMM over 64-256 workgroups, a parity-tagged partial hand-off, one wave per
token for the top-8, one workgroup for the sort, the quant from the GEMM's LDS tiles). Above: the routing launch
(`prefill.py`: 64 rows per workgroup, all 256 experts, quant and top-8 fused, per-tile expert counts) and the sort
launch (`sort.py`).

## Entry points
- `router_sigmoid_bias_top8_e256_h8192`: the routing (an `amd_kernels.warm_up` entry: the first call compiles every
  row tier); `make_routing`: its output buffers for one n (graph capture). `sort=False` (both) leaves out the local
  experts' sort, for callers whose experts sort the top-8 themselves.
- `shuffle_weight`, `shuffle_weight_` (in place), `unshuffle_weight`: the gate's load-time layout.
- `sort_routes`: the sort alone for a given top-8; `block_m_for`: the experts' row block of n.
The row-count dispatch is `host._route`; the decode splits are `decode.CONFIG`.

## Performance
MI355X, graph replay, median us; decode: 80 cold gate copies, prefill: 4 (`benchmark_router.py`). Baseline: the path
the server runs for this layer today (gate GEMM, top-8 and the experts' sort + quant as separate launches; above 1024
rows the experts' quant launch and their device-side torch sort).

| n | 7 | 14 | 28 | 56 | 72 | 112 | 144 | 224 | 288 | 336 | 448 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 10.0 | 11.3 | 13.8 | 16.3 | 17.1 | 17.3 | 17.3 | 18.2 | 22.1 | 22.7 | 22.5 |
| this | 8.0 | 8.1 | 8.2 | 8.6 | 9.6 | 10.0 | 11.1 | 12.9 | 15.2 | 16.6 | 19.8 |

| n | 2048 | 4096 | 8192 | 16384 | 32768 |
|---|---|---|---|---|---|
| baseline | 222.2 | 250.1 | 302.6 | 411.7 | 616.0 |
| this | 133.9 | 139.0 | 159.6 | 187.4 | 414.2 |

From 449 to 1024 rows the routing launch (about 130 us below 4096 rows: each workgroup streams the whole gate) loses
to the experts' fused sort path: callers keep theirs there.

## Tests
```bash
python3 -m pytest tests/moe/router_sigmoid_bias_top8_e256_h8192 -q
python3 benchmarks/moe/router_sigmoid_bias_top8_e256_h8192/benchmark_router.py [decode|prefill] [n ...]
python3 benchmarks/moe/router_sigmoid_bias_top8_e256_h8192/sweep_decode.py [n ...]
```
