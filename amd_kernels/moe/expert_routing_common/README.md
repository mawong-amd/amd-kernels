# Expert routing entry, routed by shape

## What it does

The gate GEMM, sigmoid + correction bias top-k and everything one expert-parallel rank's routed experts take (their
sort, the MXFP8 rows), keyed by (hidden, experts, top_k): (8192, 256, 8) -> `router_sigmoid_bias_top8_e256_h8192`
(Amazon Ergo; its experts: `relu2_norm_experts`). Numerics are the package's `reference.py`.

## Entry points

- `expert_routing`: the routing; `expert_routing_blocker` (shape, dtypes and the row counts where it wins),
  `expert_routing_shapes`.
- `prepare_expert_routing`: the routing with its gate shuffled and every row tier compiled (a handle), or the reason;
  `sort=False` for callers whose experts sort the top-k themselves (no expert sort in the routing).

Dispatch: `_ROUTES` and `ROWS` in `host.py`; a shape package is imported on the first call of its key.

## Performance

The entry adds only the dispatch in front of the package's call; the package's README holds its times and the
measurement behind `ROWS`.

## Tests

```bash
HIP_VISIBLE_DEVICES= python3 -m pytest tests/moe/expert_routing_common -q   # host only
```
