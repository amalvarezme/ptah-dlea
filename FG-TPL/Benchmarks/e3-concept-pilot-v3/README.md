# E3 synthetic concept pilot v3 — Applied-AI diagnostic (`r06` / `v06`)

**Status:** Development-only synthetic concept pilot (no real data, no `shift` family, no confirmatory verdict).  
**Paper type:** `applied-ai` (`.papersmith/paper_type.json`). The deliverable is a deployable, failure-aware selective-reporting rule (`FG-TPL`) whose behavior is verified across representations before touching real panels.  
**Outputs:** `summary.json` (`375.9 s` CPU wall time, `valid=12`, `attempts=96`, strict caliper `0.25 SD`, train-only `K ∈ {2..6}`, conditional stability `B_i^cond`).  
**Tests:** `tests/test_e3_concept.py` (`3 passed in 64.15s`).  
**Checkpoints (frozen, no optimization):**
- `conv`: `FG-TPL/Models/dynamic-v05-s1701/conv-w8-s1701-D0.npz` (SHA-256 `9a613baf081b2e6ba94611dd91b2c0144a0825def173e8c358be6996d1d98312`)
- `transformer`: `FG-TPL/Models/dynamic-v05-s1701/transformer-w8-s1701-D0.npz` (SHA-256 `ac2ed2fa4f5a1c3fa9446b7e4b4bf5ffbca0d9dd36d456faaaeaf4f45d486d29`)

## Comparison table

| Family | Encoder | `K` | Auditable | `F_pop` | `ΔF_XAI` | `gen_flip` (`1−B5`) | `cf_dist` | `B7` | `B7+B5` | Placebo |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `discrete` | `identity` | 3 | 148/177 | 0.104 | 0.108 | 0.108 | 0.597 | 0.017 | 0.000 | 0.006 |
| `discrete` | `conv_frozen` | 5 | 141/177 | 0.311 | 0.259 | 0.437 | 0.189 | 0.169 | 0.107 | 0.062 |
| `discrete` | `conv_frozen_norm` | 2 | 151/177 | 0.374 | 0.404 | 0.283 | 0.241 | 0.096 | 0.068 | 0.011 |
| `discrete` | `transformer_frozen` | 2 | 152/177 | 0.084 | 0.106 | 0.060 | 0.460 | 0.011 | 0.000 | 0.000 |
| `discrete` | `transformer_frozen_norm` | 2 | 147/177 | 0.107 | 0.095 | 0.069 | 0.574 | 0.000 | 0.000 | 0.006 |
| `N0` (AR noise) | `identity` | 2 | 132/172 | 0.026 | 0.019 | 0.043 | 0.321 | 0.000 | 0.000 | 0.000 |
| `N0` (AR noise) | `conv_frozen` | 2 | 127/172 | 0.288 | 0.278 | 0.238 | 0.188 | 0.076 | 0.052 | 0.017 |
| `N0` (AR noise) | `conv_frozen_norm` | 2 | 133/172 | 0.256 | 0.220 | 0.237 | 0.197 | 0.209 | 0.110 | 0.076 |
| `N0` (AR noise) | `transformer_frozen` | 2 | 135/172 | 0.097 | 0.108 | 0.111 | 0.283 | 0.081 | 0.017 | 0.041 |
| `N0` (AR noise) | `transformer_frozen_norm` | 2 | 133/172 | 0.076 | 0.076 | 0.103 | 0.266 | 0.070 | 0.012 | 0.023 |
| `N1` (continuum) | `identity` | 2 | 130/167 | 0.024 | 0.024 | 0.060 | 0.283 | 0.000 | 0.000 | 0.000 |
| `N1` (continuum) | `conv_frozen` | 2 | 124/167 | 0.232 | 0.220 | 0.205 | 0.209 | 0.066 | 0.030 | 0.012 |
| `N1` (continuum) | `conv_frozen_norm` | 5 | 128/167 | 0.275 | 0.214 | 0.399 | 0.138 | 0.222 | 0.180 | 0.150 |
| `N1` (continuum) | `transformer_frozen` | 2 | 133/167 | 0.098 | 0.105 | 0.071 | 0.242 | 0.012 | 0.000 | 0.000 |
| `N1` (continuum) | `transformer_frozen_norm` | 2 | 137/167 | 0.079 | 0.095 | 0.066 | 0.248 | 0.000 | 0.000 | 0.000 |
| `N2` (common shock) | `identity` | 2 | 96/177 | 0.089 | 0.082 | 0.120 | 0.373 | 0.000 | 0.000 | 0.000 |
| `N2` (common shock) | `conv_frozen` | 2 | 100/177 | 0.381 | 0.394 | 0.268 | 0.224 | 0.096 | 0.073 | 0.028 |
| `N2` (common shock) | `conv_frozen_norm` | 2 | 116/177 | 0.343 | 0.319 | 0.289 | 0.208 | 0.141 | 0.096 | 0.040 |
| `N2` (common shock) | `transformer_frozen` | 2 | 109/177 | 0.074 | 0.084 | 0.087 | 0.346 | 0.017 | 0.006 | 0.000 |
| `N2` (common shock) | `transformer_frozen_norm` | 2 | 121/177 | 0.040 | 0.030 | 0.047 | 0.393 | 0.028 | 0.000 | 0.011 |

## What this decides for the Applied-AI design

1. **L2 normalization does NOT cure `conv_frozen`:** `conv_frozen_norm` actually **increases** false `B7` acceptance on nulls (`N0`: `0.076 → 0.209`, `N1`: `0.066 → 0.222`, `N2`: `0.096 → 0.141`). The fragility comes from the width-3 convolutional reconstruction encoder's local edit sensitivity (`gen_flip = 0.205–0.437`, `cf_dist = 0.138–0.241`), not latent norm scaling.
2. **`MaskedTransformer` behaves cleanly (close to `identity`):** `gen_flip = 0.047–0.111` and `cf_dist = 0.242–0.574` across all four families.
3. **`B7 + B5` strongly suppresses false null acceptances on well-behaved encoders:**
   - `transformer_frozen`: `N0` `0.081 → 0.017`, `N1` `0.012 → 0.000`, `N2` `0.017 → 0.006`.
   - `transformer_frozen_norm`: `N0` `0.070 → 0.012`, `N1` `0.000 → 0.000`, `N2` `0.028 → 0.000`.
   - `identity`: `0.000` on all three nulls.
   - `conv_frozen` still leaks `0.030–0.073` even with `B5` (`0.096–0.180` when L2-normalized).
4. **Actionable engineering takeaway (Applied-AI):** do **not** treat `ΔF_XAI > 0` alone as sufficient when pairing `FG-TPL` with an unconstrained masked ConvAE. Candidate improvements for the next full-refit revision are (a) promoting `MaskedTransformer` / sensitivity-regularized embeddings beside `identity`, and (b) testing **`B7 + B5`** as an explicit ablation arm against `B7` in `E3`.
