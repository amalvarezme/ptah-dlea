# Synthetic encoder pilot | r05 / v02

**Local CPU, one seed, synthetic development data only.** The objective is
masked reconstruction error, not forecast error, cluster quality or evidence
of a better explanation. No held-out shift, real observations or prior model
weights entered these fits.

![Training and validation curves](Results/synthetic-pilot-v02/curves.svg)

## Validation results

Lower is better. The initial value was measured before training using the
same fixed validation mask. The fitter selects only among trained epochs.

| Encoder | Width | Initial MSE | Best MSE | Selected epoch | Stopped at | Fit time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Convolution | 8 | 0.36365 | 0.36177 | 1 | 9 | 33.8 ms |
| Transformer | 8 | 0.43789 | 0.38642 | 5 | 13 | 39.9 ms |
| Convolution | 4 | 7.21793 | 7.06949 | 5 | 13 | 87.1 ms |
| Transformer | 4 | 7.05288 | 7.06281 | 1 | 9 | 52.9 ms |

At W8, convolution had the lowest validation loss but improved by only
0.52% from initialization. The Transformer improved by 11.75% from a higher
starting loss. At W4, even the best trained Transformer was slightly worse
than its initialization. Early stopping is not evidence of convergence.

The validation sets and scaling differ by width. At W4 the three largest
row errors account for 65.4% of total squared error for convolution and
65.0% for the Transformer. For each restored checkpoint this is the sum of
the three largest per-row masked squared errors divided by their total.
Both peak at validation row 69 (zero-based), with a visible L2 scale of
0.03382 versus a median of 0.25398. No rows were removed. A sensitivity
check on short-window normalization is warranted before choosing an encoder.

## Reproduction and boundaries

Use the target interpreter and the implementation at `8aa6806`. The
[summary](Results/synthetic-pilot-v02/summary.json) records source and input
hashes, model configuration, elapsed fit times and artifact digests.

1. Use four CPU threads. Recreate `synthetic_split(width)` from
   `FG_TPL_Benchmark.synthetic_timing` and match the [timing
   record](Results/synthetic-timing.json). The five development mechanisms
   use separate simulation replicas for training and validation. W8 has
   47 and 51 windows, W4 has 134 and 152. Class labels are not inputs.
2. Initialize `build_encoder(kind, width, seed=1701)` independently for
   each row. The authorized run used `fit_masked` with seed 1701, Adam
   at 0.001, batches of 32, an 80-epoch ceiling and patience eight.
   Training masks vary; the validation generator uses seed 1702. The loss
   averages squared errors only on hidden positions after normalization
   using visible positions. Compare within a width, not across widths.
3. Verify the [44 epoch records](Results/synthetic-pilot-v02/history.csv)
   against each selected epoch. The first epoch matched the prior four-thread
   timing check for each model. Training took 0.214 s in total, excluding
   setup and replay. The full process took 1.65 s and peaked at 283 MiB.
4. The [checkpoint archive](Models/synthetic-pilot-v02.npz) stores numeric
   arrays keyed by `<arm>/<state_dict key>`. Load with `allow_pickle=False`,
   remove the arm prefix and restore the matching architecture. Replaying
   the original validation mask reproduced all four minima exactly.

These are development observations, not a new test sample. There is no
independent test, significance decision, fitted medoid library or authorization
for another run. This does not close the full E0–E3 proof of concept.
