# E2 | Dynamic reconstruction, protocol v05

[Implementation](../../src/FG_TPL_Benchmark/dynamic.py) · [Prepared cells](dynamic.json)

From the target root, print the plan with the local interpreter:

    .venv/bin/python -B -m FG_TPL_Benchmark.dynamic

The command has no training option. It checks the v05 document hash and
the immutable v03 design ledger, reconstructs the training and validation
splits, and reports the training-only 95th percentile of absolute raw
changes in percentage points. It neither loads real data nor opens the
100 reserved panels. The v02 pilot, v03 checkpoints and v04 replay stay
bound to their original artifacts.

## One paired cell

The four combinations of convolution or Transformer and W4 or W8 use
seeds 1701–1710, each paired across the following six variants. Every arm
starts from the original R0 configuration and Adam at 0.001. The reference
floor is 1e-6. No v03 fit is silently reused.

| Arm | Training objective | Paired reference |
| --- | --- | --- |
| D0 | Original masked MSE | — |
| D1 | D0 + Huber on smoothed first-difference magnitudes | D0 |
| D2 | D0 + squared signed-margin hinge | D0 |
| D3 | D0 + both penalties | D0 |
| D4 | D3 with independent reflection, probability 0.5 | D3 |
| D5 | D3 with shuffled mask cycles and balanced reconstruction weights | D3 |

Use `development(width)` for the pinned synthetic splits and change scale.
Only visible adjusted coordinates determine normalization. In `loss`, copy
visible endpoints, invert hidden predictions using that view's statistics
and add the prior-only seasonal components before differencing. The mask
must hide one point at W4 or two adjacent points at W8. Count only edges
touching a hidden position and average them within the window. A true flat
change has no direction penalty but contributes to magnitude and MAE.

`epochs` uses the R0 permutation and mask stream on stable row IDs. D4
draws one flag per row in the original split order, independently of the
batch shuffle; the reflection also negates the seasonal component. D5 uses
a separate shuffled start order for each row and cycle. At W8 the endpoint
weight is 7/8 and the interior weight 7/16 per hidden coordinate. The sum
is not renormalized per view. After one complete cycle every position has
the same average coefficient. At W4 only the schedule changes.

## Execution boundary

`fit_cell(arm, kind, width, seed)` refuses by default. Its explicit
authorization flag is for a separately approved future local run only.
It accepts no user data or warm-start weights. A permitted call returns
the best in-memory model and a report, never a file. The initial score is
diagnostic. Select the earliest trained minimum of fixed-mask geometric
validation MSE, using patience eight and at most 80 epochs. The report
includes sample-weighted mean batch losses, unweighted component and total
parameter-gradient norms averaged by batch size, mask counts, reflections
and the final partial cycle length. Disabled penalties are still measured.

For a later frozen validation diagnostic, `validation_views` accepts the
model (or `None` for the visible mean), validation windows and the v04
floor calibrated on training windows only. Level scores are geometric MSE,
robust MSE, original-unit MSE and MAE in that order. The change endpoint
averages affected views per transition, transitions within a panel, then
panels within each family and families equally. Direction agreement,
signed attenuation and mirrored sign gaps are undefined for a flat target.
The sign gap is positive-member error minus negative-member error; retain
rise/fall groups separately before equal weighting. Diagnostics are not
additional samples or hypothesis decisions.

This implementation does not launch a campaign or perform confirmatory
tests. The previous timing measurements do not cover the gradient
diagnostics or the new objectives. Measure costs separately before launch.
