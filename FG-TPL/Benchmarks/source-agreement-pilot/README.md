# Do international and national reports document the same origin?

**Status: annotated and scored once; decision: discard.** Kappa between sources 0.38 [0.18, 0.55] against the declared 0.60, over the 37 of 60 windows labelled by both. Joint coverage (0.62) and agreement beyond the date (+0.24 [0.09, 0.37]) pass, but the rule needs the three. Full results in `summary.json`. The design, thresholds and decision rule are in `declaration.json`; the windows are in `sample.json`.
`amendment-1.json`, written before any annotation, adds seven central bank reports of Colombia and Chile to the national sources; it changes four packets and nothing else.
The packets hold third-party text and stay outside the repository.

From the root of the repository, with `PYTHONPATH=src`:

```
python -m FG_TPL_Benchmark.source_agreement sample     # done
python -m FG_TPL_Benchmark.source_agreement packets    # done
python -m FG_TPL_Benchmark.source_agreement annotate --model claude-opus-5-6
python -m FG_TPL_Benchmark.source_agreement annotate --model gpt-6.3-astra
python -m FG_TPL_Benchmark.source_agreement annotate --model gemini-helium-medium
python -m FG_TPL_Benchmark.source_agreement score      # done; refuses to run while an answer is missing
```
