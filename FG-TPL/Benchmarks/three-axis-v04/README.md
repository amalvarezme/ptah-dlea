# E2 | Three-axis frozen replay

**Development evidence, seed 1701.** We replayed the [28 v03 checkpoints](../regularization-v03/seed-1701/README.md) on the same 25 synthetic validation panels plus a visible-mean control per width. No training, checkpoint selection, real observations or reserved evaluation panels entered this replay. The validation panels informed both early stopping and the v04 design; these results are not an independent test.

## Visible scale and abrupt changes

![Scale distributions and largest raw jumps](diagnostics.svg)

The largest W8 rise was 2.46 percentage points (pp) in a synthetic discrete panel. Averaging the signed changes across the three masks affecting that transition gave +0.23 pp for the R0 convolution and +0.08 pp for the R0 Transformer. Positive averages alone do not imply correct direction under every mask. These examples are selected by the observed absolute change, not by model error.

The threshold is the training-only 95th percentile of absolute raw within-window changes. Copy visible endpoints, restore seasonality at hidden endpoints and difference within the same mask. Average errors and sign matches over masks affecting the transition, then transitions within supported panels, panels within family and families equally. Each of the five families has support for each direction. An absent event is not a zero error.

| Width | Direction | Threshold (pp) | Panels | Transitions | Mean-control change MAE (pp) | Model change MAE range (pp) | Models below control |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W4 | Rise | 0.69274 | 15 | 49 | 0.6010 | 0.6312–0.6455 | 0/12 |
| W4 | Fall | 0.69274 | 18 | 48 | 0.4040 | 0.3902–0.4027 | 12/12 |
| W8 | Rise | 0.68525 | 15 | 46 | 0.6532 | 0.6393–0.6576 | 6/12 |
| W8 | Fall | 0.68525 | 17 | 44 | 0.4847 | 0.4572–0.4802 | 12/12 |

Ranges and counts in this table cover R0–R5, not R5b. At W4 the 12 models matched the sign of rises in 82.9–86.9% of cases after aggregation, yet none had lower change MAE than the visible mean. Lower level error does not ensure accurate reconstruction of abrupt rises. These are masked reconstructions, not forecasts of unemployment turning points.

## Three readings of the same predictions

![Error changes against matched R0](comparison.svg)

| Encoder | Lowest geometric MSE | Lowest robust MSE | Lowest original MSE (pp²) | Lowest MAE (pp) |
| --- | --- | --- | --- | --- |
| Conv W4 | R1 · 25.93797 | R2 · 2.92815 | R2 · 0.11020 | R2 · 0.23212 |
| Transformer W4 | R4 · 25.87129 | R1 · 2.92065 | R1 · 0.10937 | R1 · 0.23080 |
| Conv W8 | R2 · 0.35785 | R2 · 0.33496 | R2 · 0.11508 | R3 · 0.24116 |
| Transformer W8 | R5 · 0.36615 | R5 · 0.34255 | R5 · 0.11805 | R5 · 0.24531 |

These are within-group minima across R0–R5, not selection recommendations. R1 changes the floor, R2 uses Huber, R3 combines both, R4 adds AdamW and R5 adds 0.1 dropout. Report R5b (0.2 dropout) separately. Every model uses its own native divisor to restore predictions. All share the same original denominator for the primary score and the same training-derived floor for the sensitivity score.

Only one of the 20 primary contrasts reversed sign: Conv W4 R2 versus R0 had 0.039% higher geometric MSE but 0.499% lower robust MSE, 2.747% lower original MSE and 1.589% lower MAE. The separate Conv W8 R5b check also reversed. Ties and reversals use unrounded differences. This does not alter the registered decision rule.

Among all 14 models per width, the highest-loss 1% of W4 windows accounted for 84.46–84.58% of geometric loss and 23.24–23.54% of robust loss. At W8 the shares were 9.82–10.38% and 8.53–9.21%. The floor affected 142 of 2,916 W4 views and 91 of 1,785 W8 views. It changes weighting, not predictions. For this concentration diagnostic only, rank windows separately per metric after averaging masks and pool the top eight W4 or three W8 windows over the full window total.

## Audit and reproduction

From the target root, use the local environment and an unused output directory. The replay writes only new numeric ledgers, not weights. It refuses an existing destination. The charts and this report are separate summaries.

```sh
.venv/bin/python -B -m FG_TPL_Benchmark.replay_v04 /tmp/new-v04-validation-replay
```

- [Manifest](manifest.json) and [replay implementation](../../../src/FG_TPL_Benchmark/replay_v04.py): check protocol and source digests, input spans, checkpoint hashes, seasonal round trip and every prior score. All 70,515 views match v03 exactly on its three original score fields.
- [Level scores](three-axis.csv) and [contrasts](contrasts.csv): reduce hidden positions, masks, windows, panels and then families. The single seed has no replication. Differences are variant minus matched R0 in each score's own units. No tests or significance claims are made.
- [Change summaries](abrupt-changes.csv) and [transition ledger](transitions.csv): 2,805 rows including controls. The end quarter is the ordinal four times the year plus the zero-based quarter. Direction agreement is a fraction, not a percentage. Zero predicted change is not a sign match.
- [W4 views](views-w4.npz) and [W8 views](views-w8.npz): load with `allow_pickle=False`. The `keys` columns identify family, replica, synthetic economy index and first quarter. `restored` axes are cell, window, mask start and position. Each array preserves signed reconstructed rates with the visible positions copied exactly. Also stored: masks, actual raw rates, seasonal profiles, visible means, and original, robust and arm-specific scales. The control uses the visible mean of the corrected values and adds back the seasonal profile.
