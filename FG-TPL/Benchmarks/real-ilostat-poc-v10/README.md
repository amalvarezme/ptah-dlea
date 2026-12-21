# First Real-Panel PoC — `oe1-ilostat-quarterly` (`CC BY 4.0`, `r09` / `v10`)

**Status:** First real-panel proof-of-concept **strictly** on `oe1-ilostat-quarterly` (`CC BY 4.0`).  
**Scope guards:** Verified SHA-256 `2068f33fb771239df052eda6776a2013aa29a6095ce3b965713bde74c74f5f50`; **zero** Eurostat breaks (`oe1-eurostat-breaks`), **zero** `PSANH`/`OE2` inputs, **zero** sealed `shift` family.  
**Outputs:** `summary.json` (`146.709 s`, Python `3.12.3`, NumPy `2.5.5`, PyTorch `2.8.0+cpu`, seed `1701`, `R = 30` full refits, `v64/a512`, `caliper = 0.50 SD`).  
**Caveat:** `2023Q1–2025Q4` is a **descriptive historical replay** (not a registered prospective holdout), `1` seed, calibration split (`2019Q1–2022Q4`) includes the pandemic, and `F5_margin` acted on `5.19%` (`11/212`) of replay origins.

## 1. `E0` Data & Split Audit

- `2,712` rows × `22` cols, `28` economies (`Europe: 19`, `Pacific Alliance: 4`, `Balkans: 3`, `Other Latin America: 2`), `2000Q1–2026Q3`.
- Calendar counts: `dev ≤ 2022Q4`: `2,302` · `replay 2023Q1–2025Q4`: `336` · `partial 2026Q1–Q3`: `74` (excluded from 4-lead targets).
- `ilostat_breaks_total`: `34` (`33` in dev); `une15_missing`: `0`; `duplicate_country_quarter`: `0`.

## 2. `E2` Representations on Real Replay (`tr = 596 ≤ 2018Q4`, `ca = 175`, `rep = 255`)

| Representation | `K` | Distortion (raw shape) | `G_K` | `silhouette` | `mean B^cond` | `mean B^full` | `ρ(B^cond, B^full)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`identity`** | `3` | **`0.6658`** | `0.7248` | **`0.2908`** | `0.9095` | `0.9519` | `0.839` |
| `UMAP+KMeans` | `3` | `0.6860` | — | — | — | — | — |
| `k-Shape` | `3` | `0.8149` | — | — | — | — | — |
| `MaskedTransformer` (`43` ep ES) | `3` | `1.0172` | `0.5796` | `0.2462` | `0.9294` | `0.8736` | `0.677` |
| `Local-Biplot(PCA)` | — | `EVR = [0.4516, 0.2031]` | — | — | — | — | — |

## 3. `E3` Real-Panel Faithfulness & Zero-Flip Certainty Paradox (`2023Q1–2025Q4`)

| Metric | `identity` (`n_aud = 247/248`) | `MaskedTransformer` (`n_aud = 246/248`) |
|---|---:|---:|
| `H1b` binary `F_i` (`f_pop / ΔF_XAI`) | `+0.0173 / +0.0202` | `+0.1167 / +0.1044` |
| **`H1b` continuous `ΔM_i` (`f_pop / ΔF_XAI`)** | **`+0.0319 / +0.0289`** | **`+0.1251 / +0.1182`** |
| `frac(F_i == 0)` (zero-flip degeneracy!) | **`90.48%`** | **`52.99%`** |
| `frac(ΔM_i > 0)` | **`88.45%`** | **`92.43%`** |
| `ρ(F_i, M_i)` vs. `ρ(ΔM_i, M_i)` | **`−0.386`** vs. **`+0.096`** | **`−0.619`** vs. **`−0.430`** |
| Native cov `B7_flip+B5` (binary) | **`0.00%` (total collapse)** | **`0.00%` (total collapse)** |
| Native cov `B7_margin_dev` | `22.75%` | `17.65%` |
| **Native cov `B7_margin_dev+B5_M` (Option A)** | **`6.27%`** | **`3.92%`** |
| Native cov `null_placebo_a0.10+B5_M` | `4.31%` | `1.57%` |

The **zero-flip certainty paradox is even stronger on real ILOSTAT trajectories** than in synthetic data: `90.48%` of `identity` episodes produce zero binary flip contrast, collapsing `B7_flip+B5` to **`0.0%`** for **both** representations, whereas `B7_margin_dev+B5_M` recovers non-empty, auditable selective reporting (`6.27%` / `3.92%`) with stronger positive `H1b` vs. placebo.

## 4. `E5` Track U Real-Panel Replay (`1,697` dev → `212` replay origins, `28/28` economies)

Country-balanced MAE (percentage points, `une15`, common replay origins):

| Model | `h1` | `h2` | `h3` | `h4` | Path MAE (CB) | Path MAE (micro) | Change MAE (CB) | Bias (CB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Local-SARIMA(1,0,0)(1,0,0,4)` | `0.3110` | **`0.3857`** | **`0.4395`** | `0.4610` | **`0.3993`** | `0.3961` | `0.3196` | `−0.0960` |
| **`F5_margin(B7_m+B5_M)`** | **`0.3096`** | `0.4109` | `0.4408` | `0.4606` | `0.4055` | **`0.3927`** | **`0.3144`** | `+0.0957` |
| `F0-Direct-Ridge` (`α=0.001`) | `0.3119` | `0.4134` | `0.4422` | `0.4626` | `0.4075` | `0.3949` | `0.3146` | `+0.0941` |
| `Coupled-Ridge(Eq.38)` (`γ=0.0`) | `0.3119` | `0.4134` | `0.4422` | `0.4626` | `0.4075` | `0.3949` | `0.3146` | `+0.0941` |
| `Shallow-MLP` (`80` ep) | `0.3391` | `0.4288` | `0.4506` | `0.4616` | `0.4200` | `0.4086` | `0.3480` | `+0.1028` |
| `Compact-N-HiTS` (`50` ep ES) | `0.3178` | `0.4445` | `0.4685` | `0.4717` | `0.4256` | `0.4133` | `0.3600` | `+0.0773` |
| `ElasticNet` | `0.3595` | `0.4523` | `0.4604` | `0.4555` | `0.4319` | `0.4183` | `0.3481` | `+0.0990` |
| `GP-RBF-Aniso` | `0.3738` | `0.4501` | `0.5351` | `0.5451` | `0.4760` | `0.4750` | `0.4412` | `+0.0670` |
| `Compact-TFT` (`28` ep ES) | `0.4401` | `0.5246` | `0.5044` | **`0.4407`** | `0.4775` | `0.4674` | `0.4335` | `+0.0086` |
| `Seasonal-Naive` | `0.5195` | `0.5331` | `0.5554` | `0.5598` | `0.5420` | `0.5307` | `0.3401` | `+0.1589` |

- **Lead-1 non-inferiority (`F5_margin − F0`, economy-clustered bootstrap `2,000` draws):** `mean = −0.0023 pp`, `95% CI = [−0.0043, −0.0005] pp`, `one-sided upper 95% = −0.0008 pp` (descriptive replay only; `use_rate = 5.19%` = `11/212` origins).
- **`Eq. (39)` directed source links (`n_min = 5`):** `0/39` edges resolved at this sample size (all honestly marked sparse/unresolved).
