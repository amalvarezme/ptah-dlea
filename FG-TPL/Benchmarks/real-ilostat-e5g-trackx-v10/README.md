# Real ILOSTAT Bridge: `E5g`, Simultaneous `H = 1..4` Bands, Track X `iTransformer` (`10` Seeds), & 4-Group Profile (`r09` / `v10`)

**Status:** Completed (`9.4 s`, strictly on `oe1-ilostat-quarterly` `CC BY 4.0`, SHA-256 verified; zero Eurostat, zero `PSANH`/`OE2`, zero sealed `shift`).  
**Code:** [`real_ilostat_e5g_trackx.py`](file://../../../src/FG_TPL_Benchmark/real_ilostat_e5g_trackx.py) · **Outputs:** `summary.json`.

## 1. Simultaneous Conformal 4-Lead Prediction Bands (`F0-Direct-Ridge`, `212` replay origins)

| Calibration Split | Nominal | Sim. half-width | Emp. sim. cov. | Per-lead cov. (under sim.) | Per-lead marginal half-width (`h1..h4`) |
|---|---:|---:|---:|---|---|
| Pre-pandemic (`2017Q1–2019Q4`, `n=212`) | `80%` | **`±1.190 pp`** | **`88.2%`** | `98.6 / 96.7 / 95.8 / 92.9%` | `0.601 / 0.737 / 0.904 / 0.922 pp` |
| Pre-pandemic (`2017Q1–2019Q4`, `n=212`) | `95%` | **`±2.772 pp`** | `100.0%` | `100 / 100 / 100 / 100%` | `1.267 / 1.726 / 1.997 / 2.527 pp` |
| Incl. pandemic (`2019Q1–2022Q4`, `n=245`) | `80%` | `±2.150 pp` | `98.6%` | `100 / 98.6 / 100 / 100%` | `0.949 / 1.442 / 1.660 / 1.841 pp` |
| Incl. pandemic (`2019Q1–2022Q4`, `n=245`) | `95%` | `±6.176 pp` | `100.0%` | `100 / 100 / 100 / 100%` | `2.113 / 3.036 / 4.505 / 4.159 pp` |

Pandemic shock tails inflate the `95%` simultaneous band by **2.2×** (`±2.77 → ±6.18 pp`).

## 2. `E5g` (`H1g`, Eqs. 29–32, 36) — Episode × Lead Explainability Alignment (`F6` vs `F7`)

- Valid origins: `1,697` dev, `212` replay (`5` interior 2-quarter edit positions).
- Lead-specific rank agreement (`raw / decoy / excess`):
  - `h1`: `−0.2717 / −0.2827 /` **`+0.0110`**
  - `h2`: `−0.1542 / −0.2179 /` **`+0.0637`**
  - `h3`: `−0.1877 / −0.2489 /` **`+0.0612`**
  - `h4`: `−0.2108 / −0.2363 /` **`+0.0255`**
- Equal-coverage `F6` vs `F7` (`mean_T = −0.0019`, `coef_T = −0.0007`):
  - `c = 0.1`: `0` swaps, `F6 − F7 = 0.0000 pp`
  - `c = 0.2`: `2` swaps, `F6 − F7 = +0.0003 pp` (`IC95 [0.0000, +0.0008]`)
  - `c = 0.3`: `4` swaps, `F6 − F7 = +0.0003 pp` (`IC95 [−0.0003, +0.0013]`)
  - `c = 0.5`: `6` swaps, `F6 − F7 = −0.0002 pp` (`IC95 [−0.0009, +0.0003]`)
- **Honest verdict (`H1g`):** Positive excess lead agreement at intermediate horizons (`h2–h3`), but **no meaningful MAE gain for `F7` over `F6`** on this short replay (`not supported`).

## 3. Track X Multivariate (`8` indicators, `1,668` dev / `196` replay origins, `26` economies)

| Model | Track | Path MAE (CB) | `h1 / h2 / h3 / h4` (CB) | Change MAE (CB) | Bias (CB) |
|---|---|---:|---|---:|---:|
| `F0-Direct-Ridge` (headline only, same roster) | U | **`0.3966`** | `0.3032 / 0.3984 / 0.4273 / 0.4576` | **`0.3067`** | `+0.0942` |
| **`Compact-iTransformer` (`10`-seed ens.)** | X | `0.4025` (`0.4153 ± 0.0106`) | `0.3076 /` **`0.3953`** `/ 0.4499 /` **`0.4571`** | `0.3117` | **`−0.0144`** |
| `F0-TrackX-Ridge` (flattened `8 × 8`) | X | `0.4646` | `0.3699 / 0.4419 / 0.5119 / 0.5347` | `0.3538` | `+0.0871` |

- `iTransformer_ens − F0_TrackU = +0.0058 pp`, `IC95 = [−0.0245, +0.0357]` (indistinguishable from headline-only `F0`, with **6.5× smaller bias**, and **`−0.062 pp` better than flattened multivariate ridge**).

## 4. 4-Group Between-Cluster Variance Share (`η²` across `K = 3` `identity` clusters, `784` dev eps)

| Labor-Indicator Group | Episodes (Ecos) | Cluster Counts | `η²` between-cluster |
|---|---:|---|---:|
| `duration` (`ltu12`) | `711` (`26`) | `[240, 131, 340]` | **`0.0387`** (`3.9%`) |
| `age` (`une1524`, `une25`) | `784` (`28`) | `[261, 147, 376]` | `0.0166` (`1.7%`) |
| `education` (`une_bas/int/adv`) | `776` (`28`) | `[258, 145, 373]` | `0.0126` (`1.3%`) |
| `part_emp` (`part15`, `emp15`) | `784` (`28`) | `[261, 147, 376]` | `0.0022` (`0.2%`) |

Headline episode *shape* clusters explain `<4%` of secondary indicator variance — confirming they must be audited separately rather than inferred from headline analogies.
