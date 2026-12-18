# MXFP8 x MXFP4 ReLU² routed experts with per-expert output RMSNorm, H8192 I4096 E32 top8 (gfx950)

## What it does

The routed experts of a 256-expert top-8 MoE with gate-only ReLU² experts, each expert's output RMS-normalized with its
own scale before the weighted top-k sum (Amazon Ergo); hidden 8192, intermediate 4096, FlyDSL only. Two splits:
- an expert-parallel rank: 32 local experts (the weights' first dimension, up to 64); GEMM1, GEMM2 and the combine;
- a tensor-parallel rank, every one of the 256 experts sliced: GEMM1 over its 512 / 1024 intermediate columns, and
  GEMM2 over its 1024 / 2048 hidden rows from the whole gathered intermediate, unnormalized; or the group's whole chain.

Weights MXFP4
(e2m1 + e8m0 per 32 K) in the layouts of AITER's `shuffle_weight_a16w4` / `shuffle_scale_a16w4` with `gate_up=False`
(the MXFP4 MoE weights a serving stack already shuffled for AITER serve as they are); activations MXFP8 (e4m3 + e8m0
per 32) or bf16 (quantized in the routing launch). Per route: GEMM1 on the scaled FP4 x FP8 MFMA (fp32), `relu(g)^2`
in fp32, requantized to MXFP8 in the GEMM1 epilogue, GEMM2, one bf16 rounding. The combine normalizes each slot over
its row with its expert's scale (`bf16(y * rsqrt(mean(y^2) + eps) * scale)`), weights it and sums a token's 8 slots in
slot order (fp32, one rounding). No output atomics: runs are bitwise repeatable, graph replay equals eager. Contract:
`reference.py` (cosine >= 0.99999).

EP in: the router's `topk_ids` as local ids (an id outside [0, E), such as -1 or another rank's expert, contributes
zero), FP32 `topk_weights`, FP32 `norm_scale [E, 8192]`. TP: `topk_ids` in [0, 256). Out: bf16 `[n, 8192]`, or with `return_slots` the
unnormalized slots. With `ring_tables` (contract: `reference.ring_slots`) the ids are global and the rank also holds
copies of the previous rank's experts, which the sort launch places min-max per step up to `host.PREFILL_ABOVE` tokens.

## Entry points

- `ExpertWeights.from_row_major` / `.from_shuffled`: the kernel layouts once, or views of tensors already in them;
  `w2_shuffled_to_rows_` re-lays w2 in place to the row layout (`w2_rows`) whose decode GEMM2 skips dead K rows.
- `mxfp4_experts`: up to 32768 tokens. With 32 local experts on gfx950, the 257–448 token combined path uses
  sorted GEMMs with the decode RMSNorm reduction order. The host dispatches and warms each mode separately.
- `kernel.compile_experts` / `host.DISPATCH`: GEMM1, GEMM2 and the normalizing combine in one launch after the sort
  launch; the token count -> tile table. One call at a time per device (`host.ready_counters`).
- `prefill` / `host.PREFILL_CONFIG`: routing sort over many workgroups with the bf16 -> MXFP8 quant, GEMM1 + GEMM2
  into sorted rows with per-tile square sums in one launch, a combine that reads each routed row once.
- `relu2_gemm1_mxfp8` / `relu2_gemm2_mxfp8` (`host.TP_GEMM*_CONFIG`): a TP rank's GEMM1 into route-major MXFP8 rows;
  its GEMM2 from those rows or an all-gather's `[tp, routes, 4096 / tp]` K blocks (`kernel._gemm2_tile`'s `gather`).
- `relu2_norm_tensor_parallel` (`tp.TensorParallelExperts`): a TP4 / TP8 group's 1-64-token steps in two launches.

## Performance

One MI355X, one TP8 + EP8 rank (256 experts, 32 local, so about one route in eight is local), bf16 tokens, graph
replay of one layer (1.14 GB of weights, past the MALL; `benchmark_experts.py`), median us per call; skewed: odds ~
1 / (rank + 1) over the 256 experts. T 162-256 run 64-column GEMM1 tiles, chosen for a served step's most loaded rank.

| T tokens | 7 | 14 | 28 | 56 | 72 | 112 | 144 | 224 | 288 |
|---|---|---|---|---|---|---|---|---|---|
| uniform | 56.0 | 76.1 | 114.1 | 170.7 | 165.1 | 190.3 | 194.1 | 213.5 | 229.4 |
| skewed | 33.1 | 53.7 | 97.0 | 110.8 | 125.0 | 167.7 | 181.1 | 208.6 | 225.3 |

| T tokens (prefill launches; one call, graph replay, median us) | 576 | 1024 | 2048 | 4096 | 8192 | 16384 | 32768 |
|---|---|---|---|---|---|---|---|
| uniform | 229.9 | 233.1 | 284.0 | 377.3 | 635.7 | 1164.2 | 2256.9 |
| skewed | 238.4 | 228.8 | 273.5 | 373.2 | 654.5 | 755.6 | 1998.1 |
| TP GEMM1, uniform, 512 / 1024 cols | - | 111 / 195 | 142 / 229 | 192 / 332 | 289 / 537 | 511 / 976 | - |
| TP GEMM2, uniform, 1024 / 2048 cols | - | 111 / 199 | 130 / 240 | 187 / 338 | 300 / 564 | 536 / 1033 | - |

Limits: up to T 448 the HBM weight stream (35.6 MB per expert); T 72 uniform reads 28 experts (1.0 GB) at 6.0 TB/s,
88% of the 6.9 TB/s pure-read ceiling of this GPU; the rest is the GEMM1 -> GEMM2 hand-off and the combine tail. At
T 2048 the prefill launches stream the 1.14 GB of weights at 4.6 TB/s; from T 8192 the GEMMs run at 2.3-2.4 PFLOP/s,
MFMA busy 57% at 2.0 GHz, held by the vector memory path (weights straight to VGPRs plus the activation DMA, one 8-wave
workgroup per CU). The TP GEMM2 reaches 1.8-2.1 PFLOP/s from T 8192, within 1.5% on an all-gather's uncached K blocks;
its XCD-contiguous tile order is worth 1.6x at 1024 columns, T 8192. The TP8 sort + fused launches, uniform routes:
138.7 us per layer at T 28.

## Tests

```bash
python3 -m pytest tests/moe/mxfp4_relu2_norm_h8192_i4096_e32_top8 -q
python3 benchmarks/moe/mxfp4_relu2_norm_h8192_i4096_e32_top8/benchmark_experts.py   # sweep_dispatch.py: the tile table
python3 benchmarks/moe/mxfp4_relu2_norm_h8192_i4096_e32_top8/benchmark_prefill.py   # sweep_prefill.py: PREFILL_CONFIG
torchrun --nproc-per-node 8 benchmarks/moe/mxfp4_relu2_norm_h8192_i4096_e32_top8/benchmark_tp_fused.py
```
