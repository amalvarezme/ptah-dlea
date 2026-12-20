# E2 | Local synthetic single-epoch measurements

20 December 2026 · protocol v03 · implementation `fb4a530` · **timing only**

All 28 cells completed one epoch each: two encoders, two widths, six
primary variants and one separate dropout sensitivity. No second epoch,
real observations, reserved panel access, saved weights or remote work.
This test measures cost. It cannot select an architecture or establish
generalization. The v02 pilot records are unchanged.

## Observations

| Workload | Cells | Optimizer steps | Sum of epoch times |
| --- | ---: | ---: | ---: |
| R0–R5 | 24 | 1,524 | 1.5827 s |
| R5b | 4 | 254 | 0.2651 s |
| Total | 28 | 1,778 | 1.8478 s |

One serial CPU process used four threads. GNU time measured 6.87 s wall
time including startup and 295,028 KiB peak RSS (288 MiB). The epoch sum
includes batch preparation, optimization and validation. Smith recorded
3.671 s of separate setup across cells. Process startup, input cross-checks
and ledger writes are not epoch time. The loop sampled one execution per
cell; there is no timing replication.

| Encoder | W8 min–max | W4 min–max |
| --- | ---: | ---: |
| Convolution | 33.0–47.5 ms | 94.9–104.4 ms |
| Transformer | 34.2–40.1 ms | 88.1–95.4 ms |

Ranges here are across variants, not uncertainty intervals. W8 had 1,065
training rows (34 batches) and 255 validation rows; W4 had 2,966 (93
batches) and 729. Batch size was 32, including final partial batches.

## Reproduction and checks

The [run manifest](run.json) pins v03 separately from the unchanged
[preparation ledger](../../Design/regularization.json). The [cell ledger](epochs.csv)
records native training loss, common normalized validation MSE, original-unit
validation MSE and MAE, wall times and pairing checksums. Training objectives
are not comparable across arms. Each cell starts independently from its
encoder and width's shared initialization.

1. For each declared cell at seed 1701, rebuild the training and validation
   splits with `FG_TPL_Benchmark.regularization.development`. Verify the
   tensor and panel-span hashes and the training-only fifth percentile.
2. Use `components` and the first epoch of `paired_batches`, with dropout
   on an isolated CPU stream seeded 1703. Apply the arm's `objective`, one
   backward pass and optimizer update per batch. Disable dropout and gradients
   for validation; use `validation_mask` (1702) and `common_scores`.
3. Check actual optimizer step counters, finite parameters and scores, identical
   initial weights within encoder and width, and identical batches and
   validation masks within width. Keep one Smith timing row per cell. No
   measurement from the old pilot is pooled into either timing file.

## Conditional resource estimates

| Block | Fits at 10 seeds | At the 80-epoch cap | Native placement |
| --- | ---: | ---: | --- |
| [R0–R5](primary/.remote-parallelism/estimate-2026-12-20.json) | 240 | 16.90–25.35 min | No eligible measured host |
| [R5b](sensitivity/.remote-parallelism/estimate-2026-12-20.json) | 40 | 2.84–4.27 min | Local if run separately |
| Both, serial | 280 | 19.74–29.62 min | Not authorized |

Smith uses (sum of arm epoch seconds × 80 + mean setup seconds) × 10
with a ±20% planning margin, not a confidence interval. It charges one
setup per seed rather than one per fit. Early stopping can shorten the
run. The estimates exclude reserved evaluation, panel resampling, artifact
storage and reporting. The primary upper bound exceeds the 20-minute local
limit. No cloud candidate was measured. Neither [primary plan](primary/.remote-parallelism/plan-2026-12-20.json)
nor [sensitivity plan](sensitivity/.remote-parallelism/plan-2026-12-20.json)
is launch permission.
