# Controls for the margin + stability confidence layer

`declaration.json` was committed before the run.

With economy and origin-quarter effects no forecaster shows an effect (Holm p >= 0.878). The lowest-volatility baseline has lower average error at its reported origins but no advantage within economies and quarters.

Reproduce:

```
.venv/bin/python -B -m FG_TPL_Benchmark.confidence_controls --output-dir FG-TPL/Benchmarks/confidence-controls
```
