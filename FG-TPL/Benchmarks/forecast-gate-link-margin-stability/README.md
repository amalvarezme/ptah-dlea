# Forecaster link with the margin + stability rule

Repeats `forecast-gate-link` with the margin + stability rule (B4) in place of the conjunctive rule. `declaration.json` was committed before the run.

- Reported origins: 68 of 155 with a decision (18 under the conjunctive rule); 20 economies have both arms.
- Path MAE is lower at reported origins for all nine forecasters. Only the TFT meets the declared rule (-0.064 pp, 95% interval [-0.112, -0.019], Holm p = 0.032).
- Correcting the reported origins does not help: path MAE +0.0026 pp for ridge and +0.0054 pp for SARIMA, both intervals including zero.

Reproduce:

```
.venv/bin/python -B -m FG_TPL_Benchmark.forecast_gate_link --rule margin_stability --output-dir FG-TPL/Benchmarks/forecast-gate-link-margin-stability
```

`ridge_reproduction_check` in `summary.json` compares with the stored conjunctive analysis, so it matches only under `--rule conjunctive`.
