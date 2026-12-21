# Paired synthetic benchmark: hard-flip `F_i` vs. continuous margin-drop `ΔM_i` (`r08`/`v08` diagnostic)

**Status:** Development-only synthetic comparison (no real data, no sealed `shift` family, core `FG_TPL` untouched).  
**Code:** [`e3_margin_drop.py`](file://../../../src/FG_TPL_Benchmark/e3_margin_drop.py) · **Tests:** [`test_e3_margin_drop.py`](file://../../../tests/test_e3_margin_drop.py) (`3 passed`).  
**Outputs:** `summary.json` (`195.5 s`, `20/20` immutable shards, `5` seeds `1701..1705`, `10` workers × `1` thread, `R = 30` full refits, `v64/a512`, `caliper = 0.50 SD`; `discrete` uses `event_aligned` `20/10/10` panels with `K = 4`, `N0/N1/N2` use `stride4_all` `5/3/5` panels with inner train-only `select_k`).

## 1. Metric tested (incumbent-anchored continuous margin drop)

For incumbent cluster `c_i` and feature coordinate `z`:

`M(z; c_i) = (min_{k≠c_i} d(z, μ_k) − d(z, μ_{c_i})) / (max(min_{k≠c_i} d(z, μ_k), d(z, μ_{c_i})) + ε)`

- Equals `prototypes.assign`'s exact relative margin when `z` stays assigned to `c_i`, hits `0` at the decision boundary, and turns strictly negative across it.
- On the exact same caliper-matched, level-anchored donor block pairs and disjoint `phase_rng` streams (`discovery`, `gate`, `audit`, `placebo`, `comparators`):
  - `ΔM_i = E[M(x̃_{i,C}; c_i) − M(x̃_{i,S*}; c_i)]` (where `S*` maximizes margin drop in `discovery`).
  - `B5_M` gates on continuous resistance `1 − mean_a E[M(x_i; c_i) − M(x̃_{i,a}; c_i)]`.

## 2. Mechanism proof (why `B7_flip` inverted the ranking)

On `discrete` (`event_aligned`):

| Representation | `frac(F_i == 0)` | `frac(ΔM_i > 0)` | `ρ(F_i, M_i)` | `ρ(F_i, err)` | `ρ(ΔM_i, M_i)` | `ρ(ΔM_i, err)` |
|---|---:|---:|---:|---:|---:|---:|
| `identity` | `0.684` | `0.899` | **`−0.650`** | **`+0.195`** | **`−0.072`** | **`+0.003`** |
| `MaskedTransformer` | `0.284` | `0.975` | **`−0.497`** | **`+0.263`** | **`−0.217`** | **`+0.062`** |

Hard-flip faithfulness `F_i` collapses to `0` on `68.4%` (`identity`) and `28.4%` (`transformer`) of episodes, strongly anti-correlates with margin `M_i`, and positively correlates with error. `ΔM_i` removes the degeneracy and is nearly orthogonal to margin and error on `identity` (and cuts coupling >2× / >4× on `transformer`).

## 3. Resolution of `H1c` risk inversion & coverage collapse (`discrete`, `event_aligned`)

- **`identity`** (`3.6/4` classes, `full_mismatch = 0.182 ± 0.098`, `n_eval = 33..45`, `n_common = 37.2`):
  - `H1b`: `F_i` `f_pop = +0.057 ± 0.017`, `ΔF_XAI = +0.060 ± 0.014` · `ΔM_i` **`f_pop = +0.074 ± 0.016`, `ΔF_XAI = +0.076 ± 0.014`**.
  - Native coverage / risk: `B4` `51.6% / 0.097`, `B7_flip` **`0.6% / 0.000 (n=1)`**, `B7_flip+B5` **`0.0% / —`**, **`B7_margin` `26.9% / 0.075 (n=5)`**, `B7_margin+B5` `21.9% / 0.088 (n=5)`, `B7_margin+B5_M` `9.7% / 0.025 (n=5)`, `placebo_margin` `5.8% / 0.100`.
- **`MaskedTransformer`** (`3.2/4` classes, `full_mismatch = 0.356 ± 0.132`, `n_eval = 33..45`, `n_common = 36.4`):
  - `H1b`: `F_i` `f_pop = +0.223 ± 0.100`, `ΔF_XAI = +0.220 ± 0.091` · `ΔM_i` `f_pop = +0.193 ± 0.051`, `ΔF_XAI = +0.194 ± 0.061`.
  - Native coverage / risk: `B4` `38.7% / 0.085`, `B7_flip` `8.2% / 0.040`, `B7_flip+B5` `4.6% / 0.167 (n=3)`, **`B7_margin` `16.8% / 0.050 (n=5)`**, `B7_margin+B5` `11.1% / 0.100 (n=5)`, **`B7_margin+B5_M` `5.0% / 0.000 (n=4)`**, `placebo_margin` `7.3% / 0.050`.

### Matched-coverage risk `R_b(c)` on `discrete` (`event_aligned`)

| Rep | `c` | `B4` | `B5` | `B7_flip` | `B7_margin` | `B7_margin+B5` | `placebo_flip` | `placebo_margin` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `identity` | `0.3` | `0.107` | `0.141` | `0.268` | **`0.082`** | **`0.082`** | `0.220` | `0.135` |
| `identity` | `0.4` | `0.099` | `0.133` | `0.244` | **`0.084`** | **`0.084`** | `0.194` | `0.124` |
| `identity` | `0.5` | **`0.089`** | `0.146` | `0.220` | **`0.089`** | **`0.089`** | `0.179` | `0.134` |
| `identity` | `0.6` | **`0.096`** | `0.144` | `0.206` | `0.112` | `0.112` | `0.170` | `0.143` |
| `identity` | `0.8` | **`0.120`** | `0.137` | `0.187` | `0.183` | `0.183` | `0.157` | `0.190` |
| `transformer` | `0.3` | **`0.102`** | `0.260` | `0.196` | `0.126` | **`0.104`** | `0.417` | `0.351` |
| `transformer` | `0.5` | **`0.179`** | `0.227` | `0.293` | `0.185` | `0.185` | `0.395` | `0.395` |
| `transformer` | `0.6` | **`0.196`** | `0.241` | `0.356` | `0.214` | `0.214` | `0.374` | `0.402` |
| `transformer` | `0.8` | **`0.264`** | `0.292` | `0.381` | `0.302` | `0.302` | `0.348` | `0.382` |

`B7_margin` cuts `c = 0.3` risk by **`−0.186`** vs. `B7_flip` on `identity` (`0.268 → 0.082`, beating `B4 = 0.107`) and by **`−0.092`** with `B7_margin+B5` on `MaskedTransformer` (`0.196 → 0.104`, tying `B4 = 0.102`). Results for `B7_margin_f05` match `B7_margin` closely because calibrated `ΔM` medians are already `0.060` (`identity`) and `0.141` (`transformer`).

## 4. Null false-acceptance tradeoff (`N0`, `N1`, `N2`, `stride4_all`)

| Null | Rep | `B4` | `B7_flip+B5` | `B7_margin` | `B7_margin+B5` | `B7_margin+B5_M` | `H1b ΔF_XAI` (flip / ΔM) |
|---|---|---:|---:|---:|---:|---:|---:|
| `N0` | `identity` | `0.428` | `0.001` | `0.189` | `0.167` | **`0.083`** | `+0.066` / `+0.057` |
| `N1` | `identity` | `0.473` | `0.000` | `0.253` | `0.237` | **`0.103`** | `+0.034` / `+0.033` |
| `N2` | `identity` | `0.411` | `0.011` | `0.137` | `0.108` | **`0.036`** | `+0.137` / `+0.086` |
| `N0` | `transformer` | `0.368` | `0.059` | `0.124` | `0.101` | **`0.050`** | `+0.170` / `+0.159` |
| `N1` | `transformer` | `0.402` | `0.002` | `0.149` | `0.116` | **`0.048`** | `+0.130` / `+0.134` |
| `N2` | `transformer` | `0.400` | `0.025` | `0.121` | `0.072` | **`0.026`** | `+0.170` / `+0.174` |

**Key takeaway for `r09`/`v09` deliberation:**
1. Replacing `F_i` with `ΔM_i` **decisively fixes the zero-flip certainty paradox** (coverage collapse + risk inversion vs. `B4`).
2. However, using only the within-sample median `τ_ΔM` lets `12.1%–25.3%` of null episodes pass (`B7_margin`), because `ΔM_i > 0` on `76%–94%` of null episodes whenever a single block happens to carry slightly higher variance/leverage.
3. Adding continuous resistance **`B5_M`** cuts null acceptance down to **`2.6%–5.0%` (`transformer`)** and **`3.6%–10.3%` (`identity`)** while keeping very low `discrete` risk (`0.025` / `0.000`).
4. **Even stronger candidate for `r09`:** keep `F_i` as a reportable binary diagnostic, promote `ΔM_i` + `B5_M` as the continuous selective-reporting score, and calibrate `τ_ΔM` against the **global null/placebo distribution (`E1`)** rather than just the within-sample median.
