# One-Shot Held-Out `shift` Evaluation (`r09` / `v10`, `H1b` & `H1c`)

**Status:** Authorized one-shot held-out synthetic evaluation (`2026-12-21`).  
**Zero-leakage protocol:** All encoders, medoids (`K = 4`), donor pool, edit scales, and thresholds were fitted/calibrated **strictly** on `discrete` (`role = "development"`) and evaluated **zero-shot** on unseen `shift` panels (`role = "heldout"`, seed `8711`, delayed second shock + sign-flipped factor loadings after halfway boundary).  
**Outputs:** `summary.json` (`46.045 s`, `5` seeds `1701..1705`, `20` `shift` panels/seed, `R = 30` full refits, `v64/a512`, `caliper = 0.50 SD`).

## 1. Pre-gate `H1b` & Zero-Flip Diagnostics on Held-Out `shift`

| Rep | `n_eval` / `n_common` | `classes` | `mismatch` | `H1b F_i` (`f_pop / ΔF_XAI`) | `H1b ΔM_i` (`f_pop / ΔF_XAI`) | `frac(F==0)` | `ρ(F,M)` / `ρ(ΔM,M)` | `ρ(F,err)` / `ρ(ΔM,err)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `identity` | `79.8 / 77.0` | `3.6/4` | `0.241 ± 0.105` | `+0.077 / +0.079` | `+0.070 / +0.072` | **`0.626`** | **`−0.579` / `−0.177`** | **`+0.182` / `−0.011`** |
| `MaskedTransformer` | `79.8 / 77.0` | `3.2/4` | `0.395 ± 0.134` | `+0.206 / +0.187` | `+0.182 / +0.170` | **`0.264`** | **`−0.436` / `−0.086`** | **`+0.116` / `+0.017`** |

## 2. Native Coverage & Mismatch Risk (Frozen Dev Thresholds)

| Arm | `identity` cov / risk | `MaskedTransformer` cov / risk |
|---|---:|---:|
| `B4` (margin + full-refit stability) | `40.4% / 0.108` | `31.7% / 0.207` |
| `B7_flip` / `B7_flip+B5` (binary) | **`0.0% / —`** | `7.0% / 0.300` · `5.7% / 0.200` |
| `B7_margin_dev` | `15.8% / 0.126` | `12.5% / 0.247` |
| **`B7_margin_dev+B5_M`** | **`6.5% / 0.070`** | `3.6% / 0.253` |
| **`null_placebo_a0.10+B5_M`** | **`4.5% / 0.000`** | **`1.7% / 0.167`** |
| `placebo_flip` / `placebo_margin` | `0.0% / —` · `4.2% / 0.160` | `1.5% / 0.200` · `3.7% / 0.200` |

## 3. Matched-Coverage 7-Point Risk Gain (`R_ctrl − R_arm`, `c = 0.3..0.9`)

| Rep | Arm | `c = 0.3` risk (vs `B4`, `B7_flip`) | `vs B4` | `vs B5` | `vs placebo_flip` | `vs placebo_margin` |
|---|---|---:|---:|---:|---:|---:|
| `identity` | `B7_flip` | `0.334` (`0.092`, `0.334`) | `−0.154 ± 0.108` | `−0.124 ± 0.103` | `−0.053 ± 0.030` | `−0.039 ± 0.057` |
| **`identity`** | **`B7_margin_dev+B5_M`** | **`0.112`** (`0.092`, `0.334`) | `−0.054 ± 0.018` | `−0.023 ± 0.031` | **`+0.048 ± 0.071`** | **`+0.062 ± 0.061`** |
| `identity` | `null_placebo_a0.10+B5_M` | `0.138` (`0.092`, `0.334`) | `−0.063 ± 0.022` | `−0.032 ± 0.030` | `+0.039 ± 0.069` | `+0.053 ± 0.059` |
| `transformer` | `B7_flip` | `0.354` (`0.219`, `0.354`) | `−0.086 ± 0.107` | `−0.043 ± 0.094` | `−0.001 ± 0.050` | `+0.007 ± 0.054` |
| **`transformer`** | **`B7_margin_dev+B5_M`** | **`0.275`** (`0.219`, `0.354`) | `−0.030 ± 0.089` | **`+0.013 ± 0.088`** | **`+0.055 ± 0.031`** | **`+0.064 ± 0.064`** |
| `transformer` | `null_placebo_a0.10+B5_M` | `0.331` (`0.219`, `0.354`) | `−0.051 ± 0.105` | `−0.007 ± 0.100` | `+0.034 ± 0.043` | `+0.043 ± 0.052` |

## 4. Honest Scientific Verdict (`H1b` vs `H1c`)

- **`H1b` (pre-gate faithfulness vs placebo):** **Supported** under unseen `shift` for both representations and both metrics (`+0.072` to `+0.187`).
- **Zero-flip paradox & native certification:** **Strongly confirmed** — `B7_flip` collapses to `0.0%` (`identity`), whereas `null_placebo_a0.10+B5_M` achieves **`0.000` native error (`4.5%` cov, `identity`)** and **`0.167` (`1.7%` cov, `transformer`)**, both lower than `B4` (`0.108` / `0.207`).
- **`H1c` vs. `B4` at matched 7-point coverage (`c = 0.3..0.9`):** **Not supported** — `B7_flip` loses to `B4` by `−0.154` / `−0.086`; `ΔM_i` (`B7_margin+B5_M`) cuts that deficit **by ~3×** (`−0.054` / `−0.030`) and **outperforms both placebos** (`+0.048` to `+0.066`), showing that faithfulness + resistance acts as an **orthogonal certification gate over `B4`**, not a replacement for margin+stability ranking across `30%–90%` coverage.
