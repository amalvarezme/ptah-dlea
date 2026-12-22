# Pre-declared localization on a second generator

`declaration.json` was committed before the run.

Margin drop is confirmed above chance for both encoders (+0.164 identity, +0.086 Transformer, Holm p < 0.001) and is below Shapley values and integrated gradients in both.

Reproduce:

```
.venv/bin/python -B -m FG_TPL_Benchmark.xai_localization_semisynthetic --output-dir FG-TPL/Benchmarks/xai-localization-semisynthetic
```
