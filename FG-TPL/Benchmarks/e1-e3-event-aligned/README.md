# E1 / E3 event-aligned separability & `H1c` matched-coverage check (`r08` / `v08`)

**Status:** Development-only synthetic calibration (no real data, no sealed `shift` family).  
**Outputs:** `summary.json` (`384.7 s`, `5` seeds `1701..1705`, `40` panels/seed, `R = 30` full refits, `valid = 64`, `attempts = 512`, `caliper = 0.50 SD`).

## 1. Root cause of prior `full_mismatch ≈ 0.75`

| Extraction (`K = 4`) | `seg_frac` (signal inside window) | Classes covered | `full_mismatch` (chance = `0.750`) |
|---|---:|---:|---:|
| `stride4_all` | `0.096` | `2.4 / 4` | `0.738 ± 0.048` |
| `segment_overlap` | `0.326` | `2.8 / 4` | `0.720 ± 0.044` |
| **`event_aligned`** | **`0.400`** | **`3.8 / 4`** | **`0.191 ± 0.085`** |

## 2. Matched-coverage risk `R_b(c)` on `event_aligned` `discrete` (`H1b` + `H1c`)

- **`identity`** (`4.0/4` classes, `full_mismatch = 0.124 ± 0.057`, `F_pop = +0.066`, `ΔF_XAI = +0.072`, `common = 68.4`):

| Coverage `c` | `B4` (margin+stab) | `B5` (resistance) | `B7` (flip gate) | `B7+B5` | `placebo` |
|---:|---:|---:|---:|---:|---:|
| `0.3` | **`0.000`** | `0.010` | `0.235` | `0.235` | `0.153` |
| `0.4` | **`0.000`** | `0.010` | `0.225` | `0.225` | `0.128` |
| `0.5` | `0.014` | **`0.010`** | `0.188` | `0.188` | `0.113` |
| `0.6` | `0.025` | **`0.020`** | `0.164` | `0.164` | `0.103` |
| `0.7` | `0.039` | **`0.034`** | `0.147` | `0.147` | `0.096` |
| `0.8` | **`0.059`** | `0.060` | `0.134` | `0.134` | `0.090` |
| `0.9` | **`0.080`** | `0.085` | `0.123` | `0.123` | `0.095` |

- **`MaskedTransformer`** (`3.6/4` classes, `full_mismatch = 0.219 ± 0.120`, `F_pop = +0.128`, `ΔF_XAI = +0.131`, `common = 68.2`):

| Coverage `c` | `B4` (margin+stab) | `B5` (resistance) | `B7` (flip gate) | `B7+B5` | `placebo` |
|---:|---:|---:|---:|---:|---:|
| `0.3` | **`0.046`** | `0.117` | `0.250` | `0.250` | `0.317` |
| `0.4` | **`0.074`** | `0.104` | `0.258` | `0.258` | `0.283` |
| `0.5` | **`0.084`** | `0.136` | `0.287` | `0.287` | `0.252` |
| `0.6` | **`0.122`** | `0.152` | `0.283` | `0.283` | `0.235` |
| `0.7` | **`0.145`** | `0.157` | `0.263` | `0.263` | `0.223` |
| `0.8` | **`0.160`** | `0.178` | `0.246` | `0.246` | `0.214` |
| `0.9` | **`0.180`** | `0.188` | `0.232` | `0.232` | `0.212` |

## 3. Core scientific discovery: the **zero-flip certainty paradox**

When the 4 discrete classes are actually separable (`full_mismatch = 0.124` / `0.219`), **the hard-flip faithfulness score `F_i` systematically penalizes the safest, highest-margin episodes**:
- Safe interior episodes rarely cross a cluster boundary under a 2-quarter edit (`I(S*) ≈ 0`, `I(C) ≈ 0` ⇒ `F_i ≈ 0`).
- Boundary episodes readily flip (`F_i ≫ 0`), yet carry the highest mismatch error.
- Consequently, `B7 = min(M/τ_M, B/τ_B, F/τ_F)` **inverts** the risk ranking relative to `B4` (`0.235` vs. `0.000` at `c = 0.3` on `identity`; `0.250` vs. `0.046` on `MaskedTransformer`), even while **pre-gate `H1b` remains positive** (`F_pop = +0.066/+0.128`, `ΔF_XAI = +0.072/+0.131`).

### Direct Applied-AI remedy to test next
Replace the binary **label-flip** faithfulness score inside `B7` with a **continuous margin-drop faithfulness score** `ΔM_i(S) = E[M(x_i) − M(x̃_{i,S})]` (decisive segment minus matched controls), which remains well-defined and informative even for safe interior episodes that never flip — eliminating the zero-flip certainty paradox without sacrificing `H1b`.
