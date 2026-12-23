# Evidence-checked explanations, declared test on recent years

**Status: read and scored once; outcome: pass.** 66 cases, 28 economies, origins 2022 to 2024. The question, the rule and what was known before are in `declaration.json`, with one amendment about the drawing of the map.
Pass: the 95% interval of the gain is above zero for each of the two readers. Any other outcome is a fail and is reported as it is.
The packets hold third-party text and stay outside the repository; `declaration.json` keeps their hash.

| SHAP confirmed by reports | Own | Others, same year | Gain | 95% interval |
|---|---|---|---|---|
| claude-opus-5-6 | 0.311 | 0.209 | +0.101 | [0.051, 0.154] |
| gpt-6.3-astra | 0.269 | 0.181 | +0.088 | [0.034, 0.146] |
| Both agree (secondary) | 0.258 | 0.177 | +0.080 | [0.028, 0.137] |

Agreement of the readers on the direction: kappa 0.88 over 396 pairs. All stated quotes are verbatim.

## What the test measures: the inputs, not the attribution

The score compares each report with the observed direction of the input; SHAP enters only as a weight. `attribution_check.py`, post hoc and asked for by the plausibility round, replaces those weights:

| Weights | Claude, recent | GPT, recent | Claude, 2008 to 2015 |
|---|---|---|---|
| Own SHAP (declared) | 0.101 | 0.088 | 0.070 |
| Size of the standardised input, no model | 0.087 | 0.080 | 0.081 |
| Own SHAP minus that | +0.015 [-0.006, 0.036] | +0.007 [-0.014, 0.028] | -0.011 [-0.027, 0.006] |
| Own SHAP minus SHAP of the peers | +0.014 [-0.007, 0.033] | +0.005 [-0.017, 0.025] | +0.013 [-0.004, 0.030] |
| Gain without total unemployment | 0.037 [-0.001, 0.080] | 0.029 [-0.012, 0.076] | 0.030 [0.003, 0.062] |
| Gain against the same group and year | 0.089 [0.039, 0.145] | 0.074 [0.015, 0.139] | 0.047 [0.006, 0.088] |

The declared test passed and stands, but it does not validate the explanation: no gain of SHAP over weights taken from the data alone was detected in any sample.
It supports this: the reports of an economy document the recent direction of the inputs of its forecast, mainly total unemployment, more than those of other economies of the same year or group do.
A reader model may also remember the economy, which the swap of documents does not cancel; this was not tested.

What the result does not show:

- Most of the gain comes from total unemployment (confirmed 0.58 and 0.60 of the times it is stated, against 0.36 and 0.35 with other reports). Education is almost never stated and holds 19% of SHAP.
- The order of economies does not repeat between periods: rank correlation of the gain with the historical one 0.22 and -0.06.
- Support does not mark safer forecasts: rank correlation with the error -0.05 and -0.12.
- By group the numbers are small (Europe 49 cases, Balkans 7, Pacific Alliance 7, Other Latin America 3).

`robustness.py` is post hoc. The interval stays above zero with tolerances of 0.1, 0.2 and 0.5 points, and the gain stays above 0.07 without any one economy.
Own SHAP weights against those of another case: p 0.009 with Claude and 0.054 with GPT, so the part owed to SHAP itself is weaker than the part owed to the data.
`compare.py` sets the results beside the historical ones. The figure uses the reading on which both models agree, fixed before any result was seen.

From the root of the repository, with `PYTHONPATH=src`, `W=../../.papersmith/cache/oe1-r05/evidence-rag-recent` and `O=FG-TPL/Benchmarks/evidence-rag-recent`:

```
python -m FG_TPL_Benchmark.evidence_rag cases --years 2022 2023 2024 --work $W --output-dir $O     # done
python src/FG_TPL_Benchmark/evidence_embed.py $W/texts.json $W/texts.npy                           # done, on the GPU
python -m FG_TPL_Benchmark.evidence_rag packets --work $W --output-dir $O                          # done
python -m FG_TPL_Benchmark.evidence_rag read --work $W --output-dir $O --model claude-opus-5-6     # done
python -m FG_TPL_Benchmark.evidence_rag read --work $W --output-dir $O --model gpt-6.3-astra       # done
python -m FG_TPL_Benchmark.evidence_rag score --work $W --output-dir $O --model claude-opus-5-6 gpt-6.3-astra   # done, once
```
