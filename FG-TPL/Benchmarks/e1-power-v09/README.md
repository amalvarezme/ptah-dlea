# E1 Synthetic Size & Power Verification (`v09`)

**Status:** Development-only synthetic calibration (no real data, no sealed `shift` family).  
**Code:** [`e1_power_check.py`](file://../../../src/FG_TPL_Benchmark/e1_power_check.py) · **Tests:** [`test_e1_power_check.py`](file://../../../tests/test_e1_power_check.py) (`2 passed`).  
**Outputs:** `summary.json` (`17.186 s`, `n_lib = 199` per null, `n_test = 200` per scenario, `28` economies `18 train / 10 eval`, `K = 4`, exact one-sided 95% Clopper-Pearson bounds).  
**`v09` E1 tolerances:** null `upper_95 ≤ 0.10` at nominal `α = 0.05`; alternative `lower_95 ≥ 0.80`.

## 1. Initial `v09` run (`discrete = 3 panels`, `n_train ≈ 35`, support `91/200` `identity`, `96/200` `transformer`)

| Rep | Metric | `N0` size (`ub95`) | `N1` size (`ub95`) | `N2` size (`ub95`) | `discrete` power vs `N0`/`N1`/`N2` (`IUT lb95`) |
|---|---|---:|---:|---:|---:|
| `identity` | `G_K` | `0.035` (`0.065` ✓) | `0.060` (`0.095` ✓) | `0.055` (`0.089` ✓) | `0.374 / 0.429 / 0.143` (`0.087` ✗) |
| `identity` | `silhouette` | `0.095` (`0.136` ✗) | `0.040` (`0.071` ✓) | `0.055` (`0.089` ✓) | `0.813 / 0.637 / 0.571` (`0.480` ✗) |
| `identity` | `refit_ARI` | `0.050` (`0.083` ✓) | `0.025` (`0.052` ✓) | `0.035` (`0.065` ✓) | `0.519 / 0.228 / 0.266` (`0.153` ✗) |
| `transformer` | `G_K` | `0.055` (`0.089` ✓) | `0.035` (`0.065` ✓) | `0.030` (`0.058` ✓) | `0.396 / 0.427 / 0.156` (`0.099` ✗) |
| `transformer` | `silhouette` | `0.090` (`0.131` ✗) | `0.090` (`0.131` ✗) | `0.050` (`0.083` ✓) | `0.615 / 0.521 / 0.417` (`0.332` ✗) |
| `transformer` | `refit_ARI` | `0.050` (`0.083` ✓) | `0.070` (`0.107` ✗) | `0.040` (`0.071` ✓) | `0.217 / 0.169 / 0.169` (`0.105` ✗) |

Under `3` panels per `discrete` unit, over half of attempts failed `fit_observed`'s support floor (`≥5` histories & `≥2` countries per cluster), severely inflating variance (`discrete mean_mismatch = 0.257` `identity`, `0.393` `transformer`).

## 2. Sample-size-matched check (`identity`, `discrete = 8 panels` ⇒ `199/200` supported, `n_tr = 71`, `n_ev = 40`, `mismatch = 0.193`)

Nulls (`N0/N1/N2`, `1` panel, `n_tr = 98–99`, `n_ev = 55`):

| Metric | `N0` mean ± sd | `N1` mean ± sd | `N2` mean ± sd | `discrete` mean ± sd | Power vs `N0` (`lb95`) | Power vs `N1` (`lb95`) | Power vs `N2` (`lb95`) | **IUT (`lb95 ≥ 0.80`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `G_K` | `0.525 ± 0.036` | `0.501 ± 0.043` | `0.566 ± 0.067` | `0.597 ± 0.055` | `0.528` (`0.467`) | `0.678` (`0.620`) | `0.085` (`0.055`) | `0.085` (`0.055` ✗) |
| **`silhouette`** | `0.115 ± 0.025` | `0.141 ± 0.037` | `0.153 ± 0.041` | **`0.290 ± 0.057`** | **`1.000` (`0.985` ✓)** | **`0.930` (`0.892` ✓)** | **`0.884` (`0.840` ✓)** | **`0.884` (`0.840` ✓)** |

## 3. Core design findings for confirmatory `E1`

1. **Sample size drives support:** `3` panels (`n_tr ≈ 35`) leaves `>50%` of `discrete` replicates unsupported for `K = 4`. At `8` panels (`n_tr = 71`, `n_ev = 40`, matching the null panel scale), support hits **`99.5%` (`199/200`)** and `mismatch` drops to **`0.193`**.
2. **`G_K` alone cannot reject `N2` (shared shock):** even at matched sample size, `N2` yields `G_K = 0.566` vs. `0.597` on `discrete` (`power = 0.085`), confirming `r09 §5.1`'s theoretical warning that smooth continuous/common-shock trajectories admit good prototypes.
3. **`silhouette` achieves full `v09` `E1` power against all three nulls simultaneously:** `power = 0.884`, **`IUT lower_95 = 0.840 ≥ 0.80`** (`vs N0 = 1.000`, `vs N1 = 0.930`, `vs N2 = 0.884`).
4. **Null library size note:** at `n_lib = 199`, `silhouette` `N0` showed `size = 0.095 (ub95 = 0.136)` — confirming why confirmatory `E1` should use the full **`B = 999`** null reference library declared in `v09`.
