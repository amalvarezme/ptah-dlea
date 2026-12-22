# Evidence-checked explanations, declared test on recent years

**Status: declared, not read.** 66 cases, 28 economies, origins 2022 to 2024. The question, the rule and what was known before are in `declaration.json`.
Pass: the 95% interval of the gain is above zero for each of the two readers. Any other outcome is a fail and is reported as it is.
The packets hold third-party text and stay outside the repository; `declaration.json` keeps their hash.

From the root of the repository, with `PYTHONPATH=src`, `W=../../.papersmith/cache/oe1-r05/evidence-rag-recent` and `O=FG-TPL/Benchmarks/evidence-rag-recent`:

```
python -m FG_TPL_Benchmark.evidence_rag cases --years 2022 2023 2024 --work $W --output-dir $O     # done
python src/FG_TPL_Benchmark/evidence_embed.py $W/texts.json $W/texts.npy                           # done, on the GPU
python -m FG_TPL_Benchmark.evidence_rag packets --work $W --output-dir $O                          # done
python -m FG_TPL_Benchmark.evidence_rag read --work $W --output-dir $O --model claude-opus-5-6     # resumable
python -m FG_TPL_Benchmark.evidence_rag read --work $W --output-dir $O --model gpt-6.3-astra       # resumable
python -m FG_TPL_Benchmark.evidence_rag score --work $W --output-dir $O --model claude-opus-5-6 gpt-6.3-astra   # once
```
