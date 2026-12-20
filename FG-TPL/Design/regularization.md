# E2 synthetic ablation | preflight only

The [prepared manifest](regularization.json) is a design, not a result or a
run authorization. The workspace supplement is `docs/OE1-R05-REGULARIZATION.md`.
Smith v02 remains the base. Do not append these cells to the earlier
[pilot](../Synthetic-pilot.md) or overwrite its inputs, timing or checkpoints.

From the target root, print the manifest without writing files:

```sh
.venv/bin/python -B -m FG_TPL_Benchmark.regularization
```

No switch starts training. The command constructs development windows and
hashes the float32 tensors and panel spans. It does not generate evaluation
panels. Each seed from 1701 to 1710 pairs every configuration within each
width and architecture. No dropout rate is chosen on evaluation data.

| Arm | Floor | Objective | Optimizer | Bottleneck dropout |
| --- | --- | --- | --- | --- |
| R0 | 1e-6 | MSE | Adam | Off |
| R1 | Training p05 | MSE | Adam | Off |
| R2 | 1e-6 | Huber | Adam | Off |
| R3 | Training p05 | Huber | Adam | Off |
| R4 | Training p05 | Huber | AdamW | Off |
| R5 | Training p05 | Huber | AdamW | 0.1 |
| R5b (separate sensitivity) | Training p05 | Huber | AdamW | 0.2 |

The first six rows give 240 fits, not 240 independent observations. R5b
would add 40 fits. Huber delta is 1; AdamW uses decoupled decay 0.01.
All arms keep batch size 32, learning rate 0.001, patience eight, ceiling
80 epochs. Use a fresh measurement before considering a run: the pilot
timing used much smaller input tensors and did not cover all objectives.

## Frozen data contract

Each split contains separate eight-economy, 48-quarter synthetic panels
from N0, N1, N2, discrete and hybrid. With generator seed 2711, the training,
validation and reserved evaluation sets use respectively 20, 5 and 20
replicas per family, separate from prior exploratory draws. Shift is absent.
Panel spans use half-open row intervals. Empty panels stay on the ledger.

| Width | Training windows | Validation windows | Training floor | Legal masks |
| --- | ---: | ---: | ---: | ---: |
| W4 | 2966 | 729 | 0.06487841 | 4 |
| W8 | 1065 | 255 | 0.20033713 | 7 |

Use the exact manifest values, not the rounded table. The fifth percentile
uses only training rows, across all legal masks, with a minimum of 1e-6.
The visible mean and scale never depend on a masked target.

## Interfaces for a later authorized runner

- `development(width, split)` accepts only train and validation. Verify both
  tensor and row-span hashes. `components` builds an unfitted model and
  optimizer. Start a fresh `paired_batches` iterator for each arm using the
  paired fit seed. Isolate stochastic dropout from the batch generator.
- Use `objective` for training only. Use `model.eval()` with the fixed
  `validation_mask` and common MSE for validation, not the native training
  loss. Record epoch zero separately; retain the earliest best trained epoch.
- `common_scores` restores predictions to seasonally corrected units before
  dividing residuals by the original visible scale. Its per-window outputs
  are common normalized MSE, original-unit MSE and MAE. Zero normalized
  prediction is the visible-mean control. At evaluation, average all legal
  masks per window, then windows per panel, then paired seeds. Keep the
  family and panel identifiers. Do not tune on reserved panels.

This preflight does not implement a campaign launcher or decide a hypothesis.
