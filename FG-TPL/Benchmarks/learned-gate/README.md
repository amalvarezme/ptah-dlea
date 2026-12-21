# Learned reliability gate (S3 of fgtpl-gate-v2)

Question: does the FG-TPL margin-drop signal add value to a *learned* reliability gate?

- Module: `src/FG_TPL_Benchmark/learned_gate.py`; tests: `tests/test_learned_gate.py`.
- `declaration.json` is written before any computation (hypothesis, decision rule, arms, features, folds, seeds, coverages, tests, model settings).
- Per-episode rows (calibration and shift sets, both encoders) come from the `xai_baselines` assay with identical seeds 1701-1725, panels, medoids, donors and edit seeds. Features: margin, stability, md, sh, ig, resistance; loss is mismatch.
- Learned arms (standardized-feature L2 logistic regression predicting `1 - loss`): `L2`, `L2+MD`, `L2+SH`, `L2+IG`. Existing arms `B4` and `FGTPL_margin_drop` (min-ratio) are scored on the same common rows. Rows with any missing feature are dropped for all arms (counts in `summary.json`).
- 2-fold cross-fitting by seed (A: 1701-1712, B: 1713-1725): fit on calibration rows of one fold, score shift rows of the other.
- Primary: per-seed mean over coverages 0.3..0.9 of risk(L2) - risk(L2+MD), one-sided Wilcoxon, Holm over the two encoders. Secondary (two-sided, Holm over four): L2+SH, L2+IG, B4, FGTPL_margin_drop versus L2+MD.

Reproduce:

```
.venv/bin/python -B -m FG_TPL_Benchmark.learned_gate --output-dir FG-TPL/Benchmarks/learned-gate            # declaration only
.venv/bin/python -B -m FG_TPL_Benchmark.learned_gate --output-dir FG-TPL/Benchmarks/learned-gate --workers 12 --execute
```

Outputs: `declaration.json`, `rows.json` (per-episode rows), `summary.json` (risks, coefficients per fold/encoder, mean risk by coverage, statistics).
