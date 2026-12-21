# Real ILOSTAT `E4` + `E6` (`LGO`/`LOEO`/`W4` pandemic) + `10`-Seed `E5` (`r09` / `v10`)

**Status:** Real-panel evaluation strictly on **`oe1-ilostat-quarterly` (`CC BY 4.0`)**.  
**Scope guards:** Verified SHA-256 `2068f33fb771239df052eda6776a2013aa29a6095ce3b965713bde74c74f5f50`; **zero** Eurostat breaks (`oe1-eurostat-breaks`), **zero** `PSANH`/`OE2`, **zero** sealed `shift` family.  
**Outputs:** `summary.json` (`34.049 s`, Python `3.12.3`, NumPy `2.5.5`, PyTorch `2.8.0+cpu`, seeds `1701..1710`).

## 1. `E4` (`H1d`, Eq. 16) — Secondary-layer divergence behind headline-matched triplets (`dev ≤ 2022Q4`)

`775/784` headline-matched triplets (`caliper = 0.35`, `mean d_intra = 0.3582`, `mean d_inter = 0.4543`), economy-clustered paired bootstrap (`4,999` resamples), Holm across the 3 primary layers:

| Layer | Role | Triplets (Ecos) | `Δ_l` mean | `IC95` | `p_one_sided` | `p_holm` | `Balkans / Europe / Other LA / Pac. All.` |
|---|---|---:|---:|---:|---:|---:|---|
| `age` (`une1524`, `une25`) | Primary | `775` (`28`) | **`+0.3571`** | `[0.2311, 0.5010]` | `0.0002` | **`0.0006`** | `+0.972 / +0.359 / +0.209 / +0.183` |
| `education` (`une_bas/int/adv`) | Primary | `696` (`28`) | **`+0.4094`** | `[0.2733, 0.5473]` | `0.0002` | **`0.0006`** | `+0.807 / +0.418 / +0.215 / +0.439` |
| `part_emp` (`part15`, `emp15`) | Primary | `775` (`28`) | **`+0.2180`** | `[0.0788, 0.3787]` | `0.0004` | **`0.0006`** | `+0.886 / −0.006 / +0.835 / +0.328` |
| `duration_comp` (`ltu12`) | Comp. | `423` (`26`) | **`+0.9247`** | `[0.7229, 1.1179]` | `0.0002` | — | `+0.630 / +0.954 / +1.072 / +0.844` |

All three primary layers exceed zero after Holm correction (`p_holm = 0.0006`). Note the regional nuance in `part_emp`: strong outside Europe (`+0.328` to `+0.886`), near zero within Europe (`−0.006`).

## 2. `E6` Transfer — Leave-One-Group-Out (`4` folds) & Leave-One-Economy-Out (`28` folds)

| Held-out Group | `n_eval` eps / orig | `identity` `dist / sil / ΔM_XAI / F_XAI` (`F==0`) | `Transformer` `dist / sil / ΔM_XAI / F_XAI` (`F==0`) | `F0` vs `SN` (Path MAE) |
|---|---:|---|---|---:|
| `Balkans` | `51 / 113` | `0.787 / 0.207 / +0.048 / +0.038` (`85.4%`) | `1.128 / 0.149 / +0.182 / +0.153` (`76.0%`) | **`1.373`** vs `1.808` |
| `Europe` | `632 / 1,365` | `0.601 / 0.314 / +0.081 / +0.090` (`63.3%`) | `0.769 / 0.242 / +0.196 / +0.180` (`18.3%`) | **`0.757`** vs `0.985` |
| `Other Latin America` | `17 / 49` | `0.633 / 0.280 / +0.026 / −0.009` (`88.2%`) | `0.786 / 0.239 / +0.074 / +0.051` (`82.4%`) | **`0.623`** vs `0.869` |
| `Pacific Alliance` | `71 / 170` | `0.778 / 0.209 / +0.039 / +0.102` (`78.3%`) | `1.159 / 0.146 / +0.137 / +0.082` (`35.0%`) | **`0.657`** vs `0.671` |

- **`identity`** beats `MaskedTransformer` on **both distortion and `silhouette` across all 4/4 held-out groups**.
- **Continuous `ΔM_i` (`H1b`) is positive on all 8/8 (`group × encoder`) folds**; binary `F_i` turns slightly negative on `Other Latin America | identity` (`−0.009`, `88.2%` zero flips).
- **`LOEO` (`28` economies, `identity`):** `dist = 0.5845 ± 0.2033`, `G_K = 0.7071`, `F0` Path MAE `= 0.7411 ± 0.3370` vs `SN = 1.0201` (**`F0` better on `26/28` economies**).

## 3. `E6` `W = 4` Pandemic Sensitivity (`2020Q2–2021Q4` = **1 shared shock**, descriptive)

- `W4` pandemic stress (`80` eps, `20` ecos): `dist = 0.4866`, `silhouette = 0.3760`, `mean_margin = 0.5496` (tighter synchronization than post-pandemic `2023–2025` `W4`: `324` eps, `28` ecos, `dist = 0.6030`, `silhouette = 0.2864`, `mean_margin = 0.4485`).
- `E5` `F0-Direct-Ridge` on `2023–2025` replay **with vs. without pandemic training rows**: `0.4075 pp` (`n = 1,697`, `change = 0.3146`) vs. `0.4143 pp` (`n = 1,476`, `change = 0.3057`) — highly stable (`Δ = 0.007 pp`).

## 4. `E5` `10`-Seed Replay (`1701..1710`, `212` origins, `28/28` economies, `2023Q1–2025Q4`, pp)

| Model | Seeds | Path MAE (CB) | `h1` (CB) | `h4` (CB) | Change MAE (CB) | 10-seed Ensemble Path MAE |
|---|---:|---:|---:|---:|---:|---:|
| `Local-SARIMA(1,0,0)(1,0,0,4)` | det. | **`0.3993`** | **`0.3110`** | `0.4610` | `0.3196` | — |
| `F0-Direct-Ridge` | det. | `0.4075` | `0.3119` | `0.4626` | **`0.3146`** | — |
| `Shallow-MLP` (`79.4` ep) | `10` | `0.4286 ± 0.0044` | `0.3437 ± 0.0067` | `0.4623 ± 0.0079` | `0.3709` | `0.4262` |
| `Compact-N-HiTS` (`36.3` ep) | `10` | `0.4335 ± 0.0122` | `0.3412 ± 0.0193` | `0.4531 ± 0.0099` | `0.3778` | `0.4239` |
| `Compact-TFT` (`37.9` ep) | `10` | `0.4765 ± 0.0097` | `0.4253 ± 0.0231` | **`0.4476 ± 0.0080`** | `0.4311` | `0.4683` |
| `Seasonal-Naive` | det. | `0.5420` | `0.5195` | `0.5598` | `0.3401` | — |

- Paired economy-clustered bootstrap (`4,999` resamples):
  - `SN − F0`: **`+0.1344 pp`**, `IC95 = [0.0589, 0.2155]`, `p = 0.0004`.
  - `SARIMA − F0`: `−0.0082 pp`, `IC95 = [−0.0476, +0.0303]`, `p = 0.6634` (indistinguishable on `2023–2025`).
- All three compact neural models underperform transparent `F0-Direct-Ridge` and `Local-SARIMA` across all `10` seeds on `W = 8` quarterly unemployment paths.
