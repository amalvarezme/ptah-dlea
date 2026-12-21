# Real ILOSTAT Pre-Pandemic Calibration + `B9`/`B10` + `5`-Seed `Transformer` (`r09` / `v10`)

**Status:** Completed (`153.3 s`, strictly on `oe1-ilostat-quarterly` `CC BY 4.0`, SHA-256 verified; **zero** Eurostat, **zero** `PSANH`/`OE2`, **zero** pandemic rows in `train ≤ 2016Q4` or `calib = 2017Q1–2019Q4`).  
**Code:** [`real_ilostat_prepand_b9_b10.py`](file://../../../src/FG_TPL_Benchmark/real_ilostat_prepand_b9_b10.py) · **Outputs:** `summary.json`.  
**Splits:** `train = 500` (`≤ 2016Q4`), `calib = 148` (`2017Q1–2019Q4`), `replay = 255` (`2023Q1–2025Q4`), `E5 dev = 1,452`, `E5 replay = 212`.

## 1. Pre-Pandemic `E3` + `B9`/`B10` on `2023Q1–2025Q4` Replay

| Metric | `identity` (`K = 3`, `1` det.) | `MaskedTransformer` (`5` seeds `1701..1705`) |
|---|---:|---:|
| Surrogate agreement (`B9`) | `0.9882` | `0.9310 ± 0.0148` |
| `B10` CF found rate (`v64/a512`) | **`0.2941`** (`>70%` censored!) | `0.7482 ± 0.0865` |
| `frac(F_i == 0)` / `frac(ΔM_i > 0)` | **`0.9044`** / **`0.8735`** | **`0.5645 ± 0.0691`** / **`0.9288 ± 0.0290`** |
| `H1b ΔF_XAI` (`F_i` / `B9_mdrop` / **`ΔM_i`**) | `+0.0195` / `+0.0203` / **`+0.0301`** | `+0.0917` / `+0.0976` / **`+0.1211 ± 0.0103`** |
| Native cov `B4` | `38.43%` | `48.86% ± 4.42%` |
| Native cov **`B7_flip+B5`** | **`0.00%`** | **`0.31% ± 0.33%`** |
| Native cov **`B9_flip`** | **`0.00%`** | `2.90% ± 1.43%` |
| Native cov `B9_margin` | `16.47%` | `17.41% ± 2.49%` |
| Native cov `B10_found_ge_tau` | `19.61%` | `40.79% ± 4.48%` |
| Native cov `B7_margin_dev` | `21.57%` | `16.94% ± 1.15%` |
| **Native cov `B7_margin_dev+B5_M`** | **`9.41%`** | **`7.06% ± 2.42%`** |
| Native cov `null_placebo_a0.10+B5_M` | `6.27%` | `1.96% ± 0.74%` |

## 2. Pre-Pandemic `F5_margin` vs. `F0` (`212` replay origins, `28/28` economies)

- `use_rate`: **`8.49%` (`18/212` origins)** — nearly doubled vs. pandemic-inclusive calibration (`5.19%`).
- `F0`: Path MAE `0.4157 pp` (`h1 = 0.3244`, `h2 = 0.4315`, `h3 = 0.4430`, `h4 = 0.4641`).
- `F5_margin`: Path MAE **`0.4147 pp`** (`h1 = 0.3221`, `h2 = 0.4313`, `h3 = 0.4429`, `h4 = 0.4626`).
- Paired `h1` difference (`F5_margin − F0`, economy-clustered bootstrap `4,999` draws): **`mean = −0.0023 pp`**, **`one-sided upper 95% = −0.0001 pp`** (`CI95 = [−0.0052, +0.0003] pp`).
