# Real-panel selectivity against a fitted null

`declaration.json` was committed before the run.

Selectivity does not exceed the null: 0.033 against a null mean of 0.045 (identity) and 0.104 against 0.111 (Transformer), Holm p = 1.0; 199 null panels, about 26 minutes with 13 workers.

Reproduce:

```
.venv/bin/python -B -m FG_TPL_Benchmark.real_ilostat_fitted_null --output-dir FG-TPL/Benchmarks/real-ilostat-fitted-null
```
