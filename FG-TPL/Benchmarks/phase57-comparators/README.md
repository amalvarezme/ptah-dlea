# Phase 5.7 Synthetic Comparator Smoke Verification (`v09`)

**Status:** Development-only synthetic smoke check (no real data, no sealed `shift` family, no `PSANH`/`OE2` dependencies).  
**Outputs:** `summary.json` (`14.645 s`, Python `3.12.3`, NumPy `2.5.5`, PyTorch `2.8.0+cpu`, seed `1701`, `epochs = 20` for neural models).  
**Provenance:** [`REPLICATION.md`](file://../../../REPLICATION.md) · [`comparators.py`](file://../../../src/FG_TPL/comparators.py)

## E2 Representation Comparators (`168` train / `94` eval `discrete` episodes, `K = 4`)

| Comparator | Eval distortion | Wall time | Status |
|---|---:|---:|:--:|
| `k-Shape` | `1.4427` | `10.953 s` | ok (`n_iter = 13`) |
| `UMAP+KMeans` | `0.9750` | `0.852 s` | ok (`embed_dim = 2`) |
| `Local-Biplot(PCA)` | — (interpretive) | `0.001 s` | ok (`EVR = [0.269, 0.220]`) |

## E5 Forecasting Ladder Comparators (`280` train / `112` eval synthetic origins, `W = 8 → H = 4`)

| Comparator | Track | Params | `h1` | `h2` | `h3` | `h4` | Path MAE | Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Seasonal-Naive` | U | `0` | `0.4299` | `0.4530` | `0.4257` | `0.4250` | `0.4334` | `0.000 s` |
| `Local-SARIMA(1,0,0)(1,0,0,4)` | U | `0` | `0.3982` | `0.4655` | `0.4259` | `0.4421` | `0.4329` | `0.952 s` |
| `F0-Direct-Ridge` | U | `44` | `0.2880` | `0.3713` | `0.3906` | `0.4348` | `0.3712` | `0.000 s` |
| `Coupled-Ridge(Eq.38)` | U | `44` | `0.3093` | `0.3860` | `0.3905` | `0.4267` | `0.3781` | `0.000 s` |
| `ElasticNet` | U | `44` | `0.2826` | `0.3670` | `0.3840` | `0.4306` | `0.3661` | `0.002 s` |
| `GP-RBF-Aniso` | U | `44` | `0.2958` | `0.3532` | `0.3584` | `0.4361` | `0.3609` | `0.830 s` |
| `Shallow-MLP` | U | `484` | `0.3228` | `0.3923` | `0.3924` | `0.4296` | `0.3843` | `0.369 s` |
| `Compact-N-HiTS` | U | `4,171` | `0.2884` | `0.3884` | `0.3884` | `0.4373` | `0.3756` | `0.112 s` |
| `Compact-TFT` | U | `3,778` | `0.3315` | `0.4029` | `0.3730` | `0.4214` | `0.3822` | `0.306 s` |
| `Compact-iTransformer` | X | `17,508` | `0.3539` | `0.4585` | `0.4038` | `0.4033` | `0.4049` | `0.261 s` |

All 13 comparators execute cleanly with finite outputs and exact shapes. These synthetic smoke metrics verify pipeline readiness only and are **not** empirical findings.
