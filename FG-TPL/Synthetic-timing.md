# Synthetic CPU timing | r05 / v02

One fresh epoch per encoder, width and thread count. **No real data, saved
weights, model selection or full run.** These are cost measurements, not a
comparison of reconstruction quality or a test of the research hypotheses.

## Measurements

| Encoder | Width | Train / validation | One thread | Four threads |
| --- | ---: | ---: | ---: | ---: |
| Masked convolution | 8 | 47 / 51 | 26.2 ms | 14.7 ms |
| Transformer | 8 | 47 / 51 | 13.6 ms | 8.4 ms |
| Masked convolution | 4 | 134 / 152 | 14.2 ms | 16.0 ms |
| Transformer | 4 | 134 / 152 | 9.2 ms | 10.2 ms |

Summing the four epoch times gives 63.2 ms with one thread and 49.3 ms with
four. Use four as a provisional single-process setting, not as an established
optimum. There is only one observation per cell. Startup dominates small
jobs: the eight independent processes took 10.0 s in total (GNU time,
including imports); maximum resident memory was 286,676 KiB in one process.
Setup covers simulation, screening, model construction and cold Adam
initialization without a step. The epoch includes training, validation and
the best-state restore. The reported loader wait is in-memory batch access,
not disk throughput.

Smith projects **3.42–5.12 seconds** for the encoder portion of one split
and one seed at the 80-epoch ceiling, using one shared setup. This is a
single-probe extrapolation (±20%), not a confidence interval. The full-scale
field uses 28 country folds and ten seeds for the same four encoder-width
combinations. It reuses tiny synthetic batches and is **not** a forecast
for actual panel sizes, nested selection, medoid stability, null simulations,
interventions or inference. Neither scale authorizes execution.

## Inputs and safeguards

Each partition uses five independent synthetic development panels (N0, N1,
N2, discrete and hybrid), each with eight economies and 48 quarters.
Generator seed 2711; replicas 2147483649 and 2147483650 separate training
and validation. The held-out shift and class labels are not used. Apply the
existing disjoint grid and past-only seasonal screen. Compare identical
float32 tensors by hash within each width. Fitting uses seed 1701, Adam
0.001 and batches of 32, with no continuation from another measurement.

The normal plan and inventory do not run this check. A separately authorized
repeat must use a fresh result location. For example, from the target root
with `OUT` set to a new `<product>/Results/timing.json`:

```sh
arm=conv-w8
n=4
export OMP_NUM_THREADS=$n MKL_NUM_THREADS=$n OPENBLAS_NUM_THREADS=1
export FG_TPL_TIMING_ARM=$arm
/usr/bin/time -f '%e %M' -o "$arm-$n.time" \
  .venv/bin/python -B ../../skills/remote-parallelism/scripts/timing_probe.py \
  --path src --setup FG_TPL_Benchmark.synthetic_timing:setup \
  --entry FG_TPL_Benchmark.synthetic_timing:epoch --arm "$arm" --out "$OUT" \
  --candidates local-cpu-1 --threads "$n" --batch-sizes 32 --num-workers 0 \
  --pin-memory false --dtype float32 --data-source cached --cap-seconds 60 \
  --scales '{"poc":{"arms":4,"folds":1,"seeds":1,"epochs":80},"full":{"arms":4,"folds":28,"seeds":10,"epochs":80}}' \
  2>"$arm-$n.json"
```

For each arm (`conv-w8`, `transformer-w8`, `transformer-w4`, `conv-w4`),
use separate processes for 1 and 4 threads. Check exactly one row and no
skipped settings per invocation. The adapter consumes a single setup per
epoch. The [native record](Results/timing.json) contains timings; the
[diagnostics](Results/synthetic-timing.json) join stderr metrics and the
two GNU time fields by arm and thread count, with source and tensor hashes.
