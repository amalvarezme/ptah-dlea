# Ablation of the conjunctive gate

`declaration.json` was committed before the run.

Margin drop alone raises risk by 0.045 (identity) and 0.073 (Transformer); resistance alone by 0.002 (not detectable) and 0.012.

Reproduce:

```
.venv/bin/python -B -m FG_TPL_Benchmark.gate_ablation --output-dir FG-TPL/Benchmarks/gate-ablation
```
