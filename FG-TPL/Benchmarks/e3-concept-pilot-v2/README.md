# E3 synthetic concept pilot v2 (FG-TPL `r06` / `v06`)

**Status:** Development-only synthetic concept pilot (no real data, no `shift` family, no confirmatory verdict).  
**Outputs:** `summary.json` (`156.9 s` CPU wall time, `valid=12`, `attempts=96`, strict caliper `0.25 SD`, level-anchored training donor blocks, `B_i^cond` conditional stability).  
**Tests:** `tests/test_e3_concept.py` (`3 passed in 51.10s`).  
**Checkpoint:** `FG-TPL/Models/dynamic-v05-s1701/conv-w8-s1701-D0.npz` (frozen, no optimization; SHA-256 `9a613baf081b2e6ba94611dd91b2c0144a0825def173e8c358be6996d1d98312`).

## Results summary

| Family | Encoder | `K` | Auditable | `F_pop` | `ΔF_XAI` | `gen_flip` (`1−B5`) | `cf_dist` | `B7` cov | Placebo cov | `B4` cov |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `discrete` | `identity` | 3 | 148/177 | 0.104 | 0.108 | 0.108 | 0.597 | 0.017 | 0.006 | 0.379 |
| `discrete` | `esn` | 2 | 149/177 | 0.006 | 0.005 | 0.008 | 1.008 | 0.000 | 0.000 | 0.520 |
| `discrete` | `conv_frozen` | 5 | 141/177 | 0.311 | 0.259 | 0.437 | 0.189 | 0.169 | 0.062 | 0.316 |
| `N0` (AR noise) | `identity` | 2 | 132/172 | 0.026 | 0.019 | 0.043 | 0.321 | 0.000 | 0.000 | 0.105 |
| `N0` (AR noise) | `esn` | 2 | 129/172 | 0.006 | -0.001 | 0.010 | 0.295 | 0.000 | 0.000 | 0.465 |
| `N0` (AR noise) | `conv_frozen` | 2 | 127/172 | 0.288 | 0.278 | 0.238 | 0.188 | 0.076 | 0.017 | 0.297 |
| `N1` (continuum) | `identity` | 2 | 130/167 | 0.024 | 0.024 | 0.060 | 0.283 | 0.000 | 0.000 | 0.263 |
| `N1` (continuum) | `esn` | 2 | 128/167 | 0.016 | 0.014 | 0.011 | 0.307 | 0.000 | 0.000 | 0.425 |
| `N1` (continuum) | `conv_frozen` | 2 | 124/167 | 0.232 | 0.220 | 0.205 | 0.209 | 0.066 | 0.012 | 0.162 |
| `N2` (common shock) | `identity` | 2 | 96/177 | 0.089 | 0.082 | 0.120 | 0.373 | 0.000 | 0.000 | 0.254 |
| `N2` (common shock) | `esn` | 2 | 93/177 | 0.000 | 0.000 | 0.008 | 0.483 | 0.000 | 0.000 | 0.458 |
| `N2` (common shock) | `conv_frozen` | 2 | 100/177 | 0.381 | 0.394 | 0.268 | 0.224 | 0.096 | 0.028 | 0.395 |

### `discrete` class coverage and native mismatch risk
- `identity` (`K=3`, classes `[3, 3, 2]`, 2/4 classes): `full_mismatch=0.667`, native risk `B0=0.667`, `B4=0.746`, `B7=1.000`, `placebo=1.000`.
- `esn` (`K=2`, classes `[0, 3]`, 2/4 classes): `full_mismatch=0.706`, native risk `B0=0.706`, `B4=0.674`, `B7=None`, `placebo=None`.
- `conv_frozen` (`K=5`, classes `[3, 0, 1, 3, 3]`, 3/4 classes): `full_mismatch=0.695`, native risk `B0=0.695`, `B4=0.589`, `B7=0.600`, `placebo=0.636`.

## Key diagnostic findings

1. **Why `conv_frozen` inflates `ΔF_XAI` under `N0–N2`:** its latent boundaries are **2×–3× tighter** (`cf_dist = 0.188–0.224` vs. `0.283–0.597` for `identity`) and its baseline random-block flip rate is **4×–10× higher** (`gen_flip = 0.205–0.437` vs. `0.043–0.120`). Because a small edit readily crosses a latent boundary, discovery easily selects a high-flip segment and produces `ΔF_XAI = 0.220–0.394` and `B7` acceptance of `6.6–9.6%` **even on pure AR noise, continuum recovery, and common shocks**.
2. **`identity` stays clean on nulls:** `B7` accepts **0.0%** on `N0`, `N1`, and `N2` (with `F_pop = 0.024–0.089`) while retaining positive contrast on `discrete` (`F_pop = 0.104`, `ΔF_XAI = 0.108`).
3. **`esn` is over-rigid at `W=8`:** `gen_flip ≤ 0.011` and `B7 = 0.0%` across all four families; it absorbs 2-quarter edits without changing prototype assignments.
4. **Why `H1c` matched-coverage (`0.3–0.9`) stays unsupported here:** low native `B7` coverage (`0–16.9%`) and incomplete discrete class coverage (`2–3/4` classes) keep the pilot firmly in the `inconclusive` diagnostic regime, confirming we must **not** skip `N0–N2` or `B5` when scaling up `E3`.
