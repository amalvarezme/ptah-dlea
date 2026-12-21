# E3 full-refit `B_i` vs. conditional `B_i^cond` pilot (`r08` / `v08`)

**Status:** Bounded synthetic development pilot (no real data, no `shift`, no confirmatory verdict).  
**Outputs:** `summary.json` (`46.9 s` CPU local, `n_refits=4`, `max_epochs=12`, `valid=10`, `attempts=80`, strict caliper `0.25 SD`, `MaskedTransformer` refitted from scratch per country resample).  
**Tests:** `tests/test_e3_full_refit.py` (`3 passed in 15.49s`).

## Comparison table

| Family | `K` | `mean(B^cond)` | `mean(B^full)` | Pearson | Spearman | `MAE` | `B4` (`cond → full`) | `B7` (`cond → full`) | `B7+B5` (`cond → full`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `discrete` | 2 | 0.782 | 0.646 | −0.278 | −0.275 | 0.465 | `0.394 → 0.245` | `0.053 → 0.011` | `0.011 → 0.000` |
| `N0` (AR noise) | 2 | 0.903 | 0.590 | +0.118 | +0.095 | 0.355 | `0.546 → 0.487` | `0.118 → 0.076` | `0.050 → 0.042` |
| `N1` (continuum) | 3 | 0.758 | 0.478 | +0.326 | +0.315 | 0.352 | `0.330 → 0.319` | `0.033 → 0.033` | `0.033 → 0.033` |

## What this proves for `FG-TPL r08` / `v08` (Applied-AI)

1. **Frozen-encoder stability `B_i^cond` cannot substitute for true full-refit `B_i`:** `B_i^cond` overestimates mean end-to-end stability by `+0.136` (`discrete`), `+0.313` (`N0`), and `+0.280` (`N1`), with `MAE = 0.352–0.465`.
2. **Poor episode-level rank tracking:** Spearman correlation between `B_i^cond` and `B_i` is only `−0.275` (`discrete`), `+0.095` (`N0`), and `+0.315` (`N1`). This empirically validates the strict separation enforced in `r08` §4 and `v08` between `B_i^cond` and confirmatory `B_i`.
3. **`B7+B5` remains a stronger null filter under full refit:** on `N0`, adding `B5` reduces `B7` acceptance from `0.076` to `0.042` (and on `N1` keeps it at `0.033`).
4. **Next scale-up implication:** confirmatory `E3` runs should use full-refit `B_i` with `R = 200` bootstrap refits and full training convergence (not 12 pilot epochs), placed on appropriate compute after timing probe approval.
