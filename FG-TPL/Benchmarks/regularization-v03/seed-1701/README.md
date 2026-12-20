# E2 | Local one-seed ablation pilot

**Scope:** synthetic development only, 20 December 2026. The 24 primary
fits and four separate R5b sensitivity fits used seed 1701. The same 25
validation panels were used for stopping and diagnostics. The 100 reserved
evaluation panels were never generated. These observations are not a
test of significance, a model selection or evidence of forecast improvement.

## Learning dynamics

![Paired learning curves for every configuration](curves.svg)

All 28 models stopped by patience, after 13–29 epochs. Each retained its
earliest best trained epoch (5–21), restoring the state after eight epochs
without improvement. All 28 improved over initialization on the fixed
validation mask. In 17 of the 24 primary fits the fixed-mask training
diagnostic improved between the retained and final epochs while validation
error increased. This is consistent with late overfitting, but selection
by early stopping itself favors such a pattern.

The blue curves use a fixed training mask in evaluation mode for comparability.
The optimization loss uses changing masks and the arm's own objective;
those values are in [history.csv](history.csv), not the blue curves.

## Descriptive comparison

![All-mask development comparison](comparison.svg)

The table identifies the smallest observed common normalized MSE within each
architecture and width among R0–R5, not a recommended configuration.
Changes in both columns use the same arm relative to its own R0.

| Encoder | Width | R0 MSE | Arm | MSE | Change | Original-unit MSE change |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Convolution | 4 | 26.08936 | R1 | 25.93797 | −0.58% | −1.57% |
| Transformer | 4 | 26.12671 | R4 | 25.87129 | −0.98% | −1.76% |
| Convolution | 8 | 0.36086 | R2 | 0.35785 | −0.83% | −2.21% |
| Transformer | 8 | 0.36983 | R5 | 0.36615 | −1.00% | −2.37% |

R1 changes only the visible-scale floor, R2 uses Huber, R3 combines them,
R4 adds AdamW and R5 adds 0.1 dropout. R5b (0.2 dropout) stays separate.
AdamW changed the normalized score by less than 0.02% relative to R3 in
each of the four settings. Dropout did not consistently lower it.
The visible-mean control scored 26.32753 at W4 and 0.40451 at W8.
Do not compare the errors of different widths directly.

**W4 remains sensitive to extreme views.** The eight highest-loss windows
out of 729 accounted for 84.46–84.58% of the pooled normalized error across
models after averaging the four mask positions per window. With only the
stopping mask the corresponding share was 46.48–47.44%. These are window
concentration diagnostics, not panel weights. No window was dropped or
reweighted to produce the common metric. The training floor and Huber
loss deliberately do not change the evaluation denominator.

## Execution and reproduction

- The [run record](run.json) pins the v03 protocol, [design](../../../Design/regularization.json),
  [one-epoch probe](../epochs.csv), source hashes, device and output hashes.
  Use the target venv at commit `3594731`, one CPU process and four threads.
  Total: 588 epochs, 35,509 updates, 38.04 s wall time, 299,968 KiB peak RSS.
  These are not timings for the full ten-seed campaign.
- Rebuild the two development splits per width with
  `FG_TPL_Benchmark.regularization.development`. Check tensor and span hashes
  before computing the training-only floor. Recreate each model and
  optimizer with `components` from scratch. Use a separate dropout stream
  seeded 1703, `paired_batches` seeded 1701 and `validation_mask` seeded
  internally at 1702. Each batch uses `objective` and one optimizer step.
  The encoder never sees the masked target. Score the fixed-mask validation
  mean across windows using `common_scores` after each epoch. Initialization
  is a diagnostic, not eligible for retention. No seed or run was restarted.
- [Summary](summary.csv) and [history](history.csv): early stopping and
  training traces. The epoch times include fitting and validation but not
  the extra fixed training diagnostic. The fit-and-check times include it.
  All first-epoch losses and validation metrics matched the timing run.
- [Numeric checkpoints](../../../Models/regularization-v03-s1701/) are
  named by cell. Load with `numpy.load(..., allow_pickle=False)`, rebuild
  the cell with its training floor, restore all tensors by name and set
  evaluation mode. All 28 restored states reproduced the three selected
  validation scores exactly.
- [Checkpoint diagnostics](validation.csv) distinguish the fixed-mask
  stopping score from the all-mask panel score. For the latter, average
  hidden positions, masks within windows, windows within each panel and
  panels equally. Each of five families has five validation panels.
  [Panel scores](validation-panels.csv) and [per-view arrays](validation-views.npz)
  include the visible-mean control. The archive contains 70,515 rows;
  `cell_index` indexes `cells`, `window` and `mask_start` are zero-based,
  and `scores` holds common normalized MSE, original-unit MSE and MAE in
  that order. The panel and window counts are not independent replications.
