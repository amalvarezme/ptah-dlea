# Synthetic `E3` `R = 200` full-refit local campaign (`r08` / `v08`)

**Status:** Development-only synthetic campaign completed (`40/40` immutable shards, `shift` sealed, no real data).  
**Outputs:** `summary.json` and `shards/<family>_s<seed>.json` (`1,369.5 s` = `22.8 min` wall time, `10` CPU workers × `1` thread, `R = 200` full refits per split, `valid = 64`, `attempts = 512`, strict caliper `0.25 SD`, seeds `1701..1710`).  
**Proposal binding:** `r08` SHA-256 `d44d01a4d7711a09f53c4e3c8c2922066e7267f8ee3e7764c346ebd1554c22bd`.

## 10-seed summary (mean ± SD across seeds `1701..1710`)

| Family | Encoder | `K` | `B^cond` | `B^full` | Spearman(`B^cond`,`B^full`) | `MAE` | `F_pop` | `ΔF_XAI` | `gen_flip` | `B4` cov | `B7` cov | `B7+B5` cov | Placebo |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `N0` | `identity` | `2.3±0.5` | `0.835±0.084` | `0.844±0.073` | `0.858±0.108` | `0.047±0.016` | `0.075±0.039` | `0.074±0.040` | `0.060±0.018` | `0.391` | `0.005` | **`0.001`** | `0.003` |
| `N0` | `transformer` | `2.9±1.4` | `0.858±0.125` | **`0.602±0.145`** | **`0.486±0.182`** | **`0.270±0.044`** | `0.160±0.065` | `0.156±0.072` | `0.142±0.079` | `0.395` | `0.060` | **`0.040`** | `0.019` |
| `N1` | `identity` | `2.0±0.0` | `0.939±0.026` | `0.939±0.023` | `0.830±0.088` | `0.016±0.007` | `0.033±0.016` | `0.029±0.013` | `0.038±0.012` | `0.450` | `0.000` | **`0.000`** | `0.000` |
| `N1` | `transformer` | `2.3±0.7` | `0.929±0.041` | **`0.705±0.092`** | **`0.408±0.235`** | **`0.250±0.077`** | `0.124±0.060` | `0.126±0.059` | `0.088±0.037` | `0.380` | `0.025` | **`0.010`** | `0.008` |
| `N2` | `identity` | `2.5±1.0` | `0.823±0.100` | `0.828±0.104` | `0.874±0.047` | `0.050±0.018` | `0.098±0.046` | `0.110±0.069` | `0.099±0.034` | `0.412` | `0.016` | **`0.003`** | `0.005` |
| `N2` | `transformer` | `2.8±1.3` | `0.869±0.097` | **`0.620±0.117`** | **`0.521±0.116`** | **`0.264±0.086`** | `0.168±0.051` | `0.161±0.061` | `0.140±0.062` | `0.386` | `0.068` | **`0.036`** | `0.021` |
| `discrete` | `identity` | `3.1±1.1` | `0.756±0.080` | `0.748±0.079` | `0.906±0.033` | `0.057±0.011` | `0.097±0.041` | `0.104±0.045` | `0.106±0.045` | `0.399` | `0.026` | **`0.009`** | `0.003` |
| `discrete` | `transformer` | `2.8±1.7` | `0.862±0.139` | **`0.605±0.145`** | **`0.461±0.169`** | **`0.273±0.041`** | `0.158±0.059` | `0.174±0.062` | `0.142±0.082` | `0.360` | `0.053` | **`0.020`** | `0.013` |

### `discrete` class coverage and native mismatch risk
- `identity`: `2.2±0.6 / 4` classes covered, `full_mismatch = 0.742±0.044`, `B4 = 0.752±0.045`, `B7 = 0.682±0.229 (n=8)`, `B7+B5 = 0.807±0.242 (n=4)`, `placebo = 0.750±0.500 (n=4)`.
- `transformer`: `1.8±0.8 / 4` classes covered, `full_mismatch = 0.756±0.042`, `B4 = 0.742±0.081`, `B7 = 0.743±0.167 (n=10)`, `B7+B5 = 0.715±0.343 (n=9)`, `placebo = 0.778±0.228 (n=6)`.

## Core conclusions

1. **The `B^cond` vs. `B^full` gap is large and systematic for `MaskedTransformer`:** freezing the encoder overestimates end-to-end stability by **`+0.224` to `+0.257`** (`MAE = 0.250–0.273`) and yields only **`ρ = 0.408–0.521`** episode-level rank agreement across all four families. For `identity`, they agree closely (`ρ = 0.830–0.906`, `MAE = 0.016–0.057`).
2. **`B7+B5` strongly suppresses spurious acceptance on all three nulls:** whereas `B4` (margin + stability alone) accepts **`38%–45%`** of `N0`, `N1`, and `N2`, `B7+B5` reduces acceptance to **`0.0%–0.3%`** (`identity`) and **`1.0%–4.0%`** (`transformer`) — cutting `B7`'s residual null rate by ~`35%–80%`.
3. **Current bottleneck for `H1c` power is class separability in `discrete`, not the gate:** under the current development noise/amplitude schedule, medoids cover only `1.8–2.2` of `4` planted classes (`full_mismatch ≈ 0.74–0.76 ≈ 3/4` chance), so `E1` power calibration must verify a separated alternative (`power ≥ 0.80`) before testing `H1c` on the sealed `shift` family.
