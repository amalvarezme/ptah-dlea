# Pareto ablation: `B7_margin_null` (`r09` Eqs. 40–42 / `v09` Option A)

**Status:** Development-only synthetic calibration (no real data, no sealed `shift` family).  
**Code:** [`margin_faithfulness.py`](file://../../../src/FG_TPL/margin_faithfulness.py) · [`e3_margin_null_pareto.py`](file://../../../src/FG_TPL_Benchmark/e3_margin_null_pareto.py)  
**Outputs:** `summary.json` (`197.5 s`, `20/20` immutable shards, `5` seeds `1701..1705`, `10` workers × `1` thread, `R = 30` full refits, `v64/a512`, `caliper = 0.50 SD`).  
**Anti-leakage rule:** `tau_{Delta M}^null(alpha_gate)` is calibrated **strictly** on the `calib` splits of the null library (`N0`, `N1`, `N2`, `pooled_null`, `placebo_disc`) and evaluated strictly on held-out `eval` splits.

## 1. Key Pareto results (`identity`)

| Policy | `tau_dm` | `discrete cov` | `discrete risk` | `N0 FA` | `N1 FA` | `N2 FA` | `max FA` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B7_flip_and_B5` (binary ref) | `0.050` | `0.000` | `—` | `0.001` | `0.000` | `0.011` | `0.011` |
| `B7_margin_dev` | `0.060` | `0.269` | `0.075` | `0.138` | `0.078` | `0.149` | `0.149` |
| **`B7_margin_dev+B5_M`** (Option A) | `0.060` | **`0.097`** | **`0.025`** | `0.071` | `0.046` | `0.038` | `0.071` |
| **`null_placebo_disc_a0.10+B5_M`** | `0.081` | **`0.085`** | **`0.025`** | **`0.049`** | **`0.027`** | **`0.029`** | **`0.049`** |
| `null_pooled_null_a0.20+B5_M` | `0.101` | `0.050` | `0.000` | `0.034` | `0.019` | `0.029` | `0.034` |
| `null_pooled_null_a0.10+B5_M` | `0.157` | `0.016` | `0.000` | `0.016` | `0.007` | `0.016` | `0.016` |
| `null_pooled_null_a0.05+B5_M` | `0.214` | `0.000` | `—` | `0.008` | `0.002` | `0.009` | `0.009` |
| `null_N2_a0.05` | `0.275` | `0.011` | `0.000` | `0.005` | `0.000` | `0.007` | `0.007` |

## 2. Key Pareto results (`MaskedTransformer`)

| Policy | `tau_dm` | `discrete cov` | `discrete risk` | `N0 FA` | `N1 FA` | `N2 FA` | `max FA` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B7_flip_and_B5` (binary ref) | `0.155` | `0.046` | `0.167` | `0.059` | `0.002` | `0.025` | `0.059` |
| `B7_margin_dev` | `0.141` | `0.168` | `0.050` | `0.106` | `0.066` | `0.127` | `0.127` |
| **`B7_margin_dev+B5_M`** (Option A) | `0.141` | **`0.050`** | **`0.000`** | **`0.042`** | **`0.020`** | **`0.037`** | **`0.042`** |
| `null_N2_a0.20` | `0.294` | `0.071` | `0.040` | `0.041` | `0.005` | `0.043` | `0.043` |
| `null_N1_a0.10` | `0.328` | `0.077` | `0.050` | `0.043` | `0.006` | `0.039` | `0.043` |
| `null_placebo_disc_a0.05` | `0.344` | `0.045` | `0.050` | `0.023` | `0.004` | `0.040` | `0.040` |
| `null_placebo_disc_a0.10+B5_M` | `0.214` | `0.015` | `0.000` | `0.023` | `0.009` | `0.026` | `0.026` |
| `null_pooled_null_a0.05+B5_M` | `0.505` | `0.010` | `0.000` | `0.001` | `0.000` | `0.000` | `0.001` |

## 3. Core empirical takeaways

1. **Option A validated:** hard-locking `alpha_gate = 0.05` on `N2` or `pooled_null` collapses discrete coverage (`0.0%–1.1%` on `identity`, `1.0%–3.6%` on `transformer`), reproducing the same starvation failure mode as hard-flip `B7`.
2. **Strict dominance on `MaskedTransformer`:** `B7_margin_dev+B5_M` beats `B7_flip_and_B5` on every axis simultaneously — higher coverage (`5.0%` vs `4.6%`), lower mismatch risk (`0.000` vs `0.167`), and lower worst-case null false acceptance (`4.2%` vs `5.9%`).
3. **Sub-5% across all three nulls on `identity`:** `null_placebo_disc_a0.10+B5_M` — requiring **no external fitted-null library** — achieves `max FA = 4.9%` (`N0=4.9%`, `N1=2.7%`, `N2=2.9%`) while preserving `8.5%` discrete coverage at `0.025` risk (vs `0.0%` for `B7_flip_and_B5`).
4. **High-coverage regime caveat:** if a downstream consumer needs `15%–27%` coverage, `B7_margin_dev` delivers `0.050–0.075` risk on `discrete` at the explicit cost of `12.7%–14.9%` worst-case null acceptance — confirming why the full Pareto curve should be reported.
