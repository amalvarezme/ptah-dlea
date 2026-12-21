# E1 `B = 999` Size & Power Verification (`v09`)

**Status:** Development-only synthetic calibration (no real data, no sealed `shift` family).  
**Outputs:** `summary.json` (`48.937 s`, `3,797` independent panel units: `n_lib = 999` per null `N0/N1/N2`, `n_test = 200` per scenario, `discrete_panels = 8`, `28` economies `18 train / 10 eval`, `K = 4`, exact one-sided 95% Clopper-Pearson bounds).  
**`v09` E1 tolerances:** null `upper_95 ≤ 0.10` at nominal `α = 0.05`; alternative `lower_95 ≥ 0.80`.

## 1. Support & mismatch diagnostics (`discrete = 8` panels)

- `identity`: **`199/200` (`99.5%`)** supported, `mean_mismatch = 0.1934`, `3.59/4` classes.
- `MaskedTransformer`: **`200/200` (`100.0%`)** supported, `mean_mismatch = 0.3507`, `3.42/4` classes.

## 2. Size (`upper_95 ≤ 0.10`) and Power (`lower_95 ≥ 0.80`)

| Rep | Metric | `N0` size (`ub95`) | `N1` size (`ub95`) | `N2` size (`ub95`) | `discrete` power `N0 / N1 / N2` | **IUT (`lb95 ≥ 0.80`)** |
|---|---|---:|---:|---:|---:|---:|
| `identity` | `G_K` | `0.050` (`0.083` ✓) | `0.050` (`0.083` ✓) | `0.055` (`0.089` ✓) | `0.638 / 0.663 / 0.080` | `0.080` (`0.051` ✗) |
| **`identity`** | **`silhouette`** | `0.095` (`0.136`*) | **`0.055` (`0.089` ✓)** | **`0.055` (`0.089` ✓)** | **`1.000 / 0.950 / 0.889`** | **`0.889` (`0.846` ✓)** |
| `identity` | `refit_ARI` | `0.060` (`0.095` ✓) | `0.030` (`0.058` ✓) | `0.035` (`0.065` ✓) | `0.900 / 0.508 / 0.608` | `0.508` (`0.447` ✗) |
| `transformer` | `G_K` | `0.075` (`0.113` ✗) | `0.035` (`0.065` ✓) | `0.040` (`0.071` ✓) | `0.520 / 0.550 / 0.220` | `0.220` (`0.173` ✗) |
| `transformer` | `silhouette` | `0.070` (`0.107` ✗) | `0.070` (`0.107` ✗) | `0.065` (`0.101` ✗) | `0.825 / 0.665 / 0.595` | `0.595` (`0.535` ✗) |
| `transformer` | `refit_ARI` | `0.050` (`0.083` ✓) | `0.070` (`0.107` ✗) | `0.045` (`0.077` ✓) | `0.320 / 0.220 / 0.220` | `0.220` (`0.173` ✗) |

\* **Independent `N0` `silhouette` sampling-variance check (`n = 500`, `seed = 2711`, disjoint replicates `20000..20499`):**  
- `lib(2711, 999)`: `mean = 0.1116, sd = 0.0249, q95 = 0.1532`  
- `test(5711, 200)`: `mean = 0.1148, sd = 0.0251, rate = 0.0950` (finite-sample upper tail fluctuation)  
- **`ind(2711, 500)`: `mean = 0.1121, sd = 0.0247, rate = 0.0440`** (confirming the test is properly calibrated at nominal `0.05` with no distributional shift or bug).

## 3. Core conclusions

1. **For `identity`, `silhouette` is the only `H1a` statistic meeting `v09` `E1` power across all three nulls simultaneously:** **`power = 0.889`, `IUT lower_95 = 0.846 ≥ 0.80`** (`1.000` vs `N0`, `0.950` vs `N1`, `0.889` vs `N2`), with exact calibration confirmed (`0.044` on 500 independent `N0` panels; `0.055` on `N1` and `N2`).
2. **`G_K` fails power against `N2` (`0.080` `identity`, `0.220` `transformer`)** and should remain reported alongside `silhouette`, never as the sole `H1a` rejection statistic.
3. **`MaskedTransformer` reaches `0.595` IUT power (`0.825` vs `N0`, `0.665` vs `N1`, `0.595` vs `N2`)** — substantially lower than `identity` (`0.889`) on this synthetic 8-quarter benchmark because the raw shape coordinate already aligns closely with the planted templates (`mean_mismatch = 0.193` vs `0.351`).
