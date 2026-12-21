# Cross-Subpopulation `E3` Robustness — `une15`, `une1524` (youth), `une25` (adult)

**Status:** Completed (`86.3 s`, strictly on `oe1-ilostat-quarterly` `CC BY 4.0`, SHA-256 verified; pre-pandemic calibration `train ≤ 2016Q4`, `calib = 2017Q1–2019Q4`, replay `2023Q1–2025Q4`, `R = 30` full refits, `v64/a512`, `caliper = 0.50 SD`; zero Eurostat, zero `PSANH`/`OE2`, zero `shift`).  
**Code:** [`real_ilostat_subpops_e3.py`](file://../../../src/FG_TPL_Benchmark/real_ilostat_subpops_e3.py) · **Outputs:** `summary.json`.

| Subpop (`med. intensity`) | Rep | `K` | `cf_found` | `frac(F==0)` | `ρ(F,M)` / `ρ(ΔM,M)` | `H1b ΔF_XAI` (`F` / `B9` / **`ΔM`**) | `B7_flip+B5` | `B9_flip` | **`B7_m+B5_M`** | **`plc_a10+B5_M`** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `une15` (`1.57 pp`) | `identity` | `3` | `30.6%` | `89.2%` | `−0.430` / **`+0.105`** | `+0.013` / `+0.025` / **`+0.033`** | **`0.00%`** | **`0.00%`** | **`7.45%`** | **`5.49%`** |
| `une15` (`1.57 pp`) | `transformer` | `3` | `76.5%` | `49.4%` | `−0.516` / `−0.256` | `+0.096` / `+0.093` / **`+0.104`** | **`0.00%`** | `3.92%` | **`7.84%`** | **`2.35%`** |
| `une1524` (`7.24 pp`) | `identity` | `3` | `28.6%` | `87.8%` | `−0.424` / **`−0.055`** | `+0.016` / `+0.030` / **`+0.035`** | **`0.00%`** | **`0.00%`** | **`17.65%`** | **`9.80%`** |
| `une1524` (`7.24 pp`) | `transformer` | `3` | `72.9%` | `49.0%` | `−0.467` / `−0.403` | `+0.144` / `+0.163` / **`+0.187`** | `3.14%` | `6.27%` | **`5.88%`** | **`1.57%`** |
| `une25` (`1.39 pp`) | `identity` | `3` | `42.4%` | `83.3%` | `−0.497` / **`−0.021`** | `+0.032` / `+0.030` / **`+0.037`** | **`0.00%`** | **`0.00%`** | **`8.63%`** | **`5.49%`** |
| `une25` (`1.39 pp`) | `transformer` | `3` | `82.8%` | `46.2%` | `−0.400` / `−0.324` | `+0.097` / `+0.104` / **`+0.123`** | `1.57%` | `5.88%` | **`3.92%`** | **`1.96%`** |

Across a **5.2× volatility span** (`1.39 pp` adult to `7.24 pp` youth), **all 6/6 `(subpopulation × encoder)` cells** replicate:
1. Strong zero-flip degeneracy (`83.3%–89.2%` `identity`, `46.2%–49.4%` `transformer`) and total collapse (`0.00%`) of both `B7_flip+B5` and `B9_flip` on `identity`.
2. Near-orthogonal margin coupling for `ΔM_i` on `identity` (`−0.055` to `+0.105` vs `−0.424` to `−0.497` for `F_i`).
3. Higher `H1b ΔF_XAI` for `ΔM_i` than both binary `F_i` and linear surrogate `B9_mdrop` on **6/6** cells.
4. High `B10` censoring (`57.6%–71.4%` without a verified flip inside budget on `identity`).
