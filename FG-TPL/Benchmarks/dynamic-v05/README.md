# E2 | D0–D5 local CPU timing

20 December 2026 · [v05 design](../../Design/dynamic.md) · **one synthetic
development epoch per cell**. This is a cost and wiring check, not a model
ranking. No saved weights, reserved evaluation panels, real inputs or remote
hosts were used. The earlier pilot and its timing records are unchanged.

## Measurements

| Configuration | Cells | Updates per cell | Epoch range | Sum |
| --- | ---: | ---: | ---: | ---: |
| Convolution W4 | 6 | 93 | 275.0–290.1 ms | 1.6929 s |
| Transformer W4 | 6 | 93 | 254.6–259.8 ms | 1.5501 s |
| Convolution W8 | 6 | 34 | 102.6–114.4 ms | 0.6396 s |
| Transformer W8 | 6 | 34 | 101.3–103.3 ms | 0.6158 s |

The 24 CPU cells ran sequentially, four threads each, with 1,524 optimizer
updates. GNU time measured 10.39 s wall time and 298,612 KiB peak RSS
(291.6 MiB). Native timing summed to 4.4984 s for epochs and 4.2313 s for
setup. The additional all-mask validation pass took 0.1873 s in total,
outside the epoch clock. Process startup and record checks account for
the rest. The ranges are across variants, not replicate intervals.

## All-transition validation MAE

Errors below are in percentage points. Average only the masks affecting each
edge, then transitions within panel, panels within family and families equally.
This is the v05 development diagnostic, not the abrupt-change subset or the
fixed-mask stopping criterion. Compare D1–D3 with D0 and D4–D5 with D3.

| Encoder | D0 | D1 | D2 | D3 | D4 | D5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Conv W4 | 0.239164 | 0.239188 | 0.239001 | 0.239020 | 0.240192 | 0.239390 |
| Transformer W4 | 0.234174 | 0.233024 | 0.232369 | 0.231492 | 0.236104 | 0.237787 |
| Conv W8 | 0.265490 | 0.264213 | 0.264581 | 0.263983 | 0.263030 | 0.264274 |
| Transformer W8 | 0.268248 | 0.267580 | 0.267878 | 0.267833 | 0.266524 | 0.268007 |

D3 had 0.06–1.15% lower change MAE than D0. Reflection (D4) had lower
error than D3 at W8 but higher error at W4. D5 has exercised only the first
start of each shuffled cycle, not a full cycle of four or seven starts.
No inference about overfitting, sign preference or generalization follows.
On the separate geometric validation measure, 23 of 24 cells improved
over initialization. Transformer W4 D4 went from 4.13609 to 4.14767.

## Pairing and interpretation

- Source revision: target commit `94a570a`. The [manifest](run.json) pins
  v05, the prepared design and the source hashes. Seed 1701, fixed validation
  mask seed 1702, one process, CPU float32 encoders, Adam at 0.001, batch 32.
  Input sizes (training/validation): W4 2,966/729; W8 1,065/255.
- Each call used the existing `dynamic.fit_cell` gate with one authorized
  epoch and no warm start. The native sweep ran setup once per cell and
  reused that verified split for its fit. The epoch included model and Adam
  construction, the initial validation reading, batch generation, component
  gradients, training, validation and best-state restoration. The timing
  adapter observed the batch iterator and optimizer step counts.
- The [cell ledger](epochs.csv) includes unweighted gradient norms, component
  losses, combined objective, fixed-mask scores and all-transition MAE.
  D0 matched the prior R0 first-epoch training and geometric validation
  losses exactly in all four settings. Initial parameters, episode order
  and validation masks were paired. Training masks differed only for D5;
  D4 reflected 1,480 W4 and 530 W8 presentations per encoder.
- In D3 the mean magnitude and direction gradient norms were 7.2–10.5% of
  the reconstruction norm at W4 versus 37.2–53.8% at W8. These are ratios
  of logged mean norms, not shares of the total gradient. Equal coefficients
  do not imply equal influence. The weights were not adjusted.

## Planning, not launch authorization

Smith's [native measurements](Results/timing.json), [estimate](.remote-parallelism/estimate-2026-12-20.json)
and [local plan](.remote-parallelism/plan-2026-12-20.json) cover one CPU
setting only. A conditional 80-epoch projection uses the sum of the 24
epoch times times 80 plus mean setup per seed, with a ±20% margin:

| Scope | Projected CPU time at the ceiling |
| --- | ---: |
| One seed, 24 fits | 4.8–7.2 min |
| Ten seeds, 240 fits | 48–72 min |

Only the single-epoch check was run. The projections are not confidence
intervals. Early stopping could shorten the runs; repeated validation,
checkpoint output and full evaluation can add time. The ten-seed upper
bound exceeds the 20-minute local placement threshold. No cloud host has
been measured or authorized. A longer pilot requires separate approval.
