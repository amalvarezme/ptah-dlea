# Do international and national reports document the same origin?

**Status: declared, not annotated.** The design, thresholds and decision rule are in `declaration.json`; the windows are in `sample.json`.
The packets hold third-party text and stay outside the repository.

From the root of the repository, with `PYTHONPATH=src`:

```
python -m FG_TPL_Benchmark.source_agreement sample     # done
python -m FG_TPL_Benchmark.source_agreement packets    # done
python -m FG_TPL_Benchmark.source_agreement annotate --model claude-opus-5-6
python -m FG_TPL_Benchmark.source_agreement annotate --model gpt-6.3-astra
python -m FG_TPL_Benchmark.source_agreement annotate --model gemini-helium-medium
python -m FG_TPL_Benchmark.source_agreement score      # refuses to run while an answer is missing
```
