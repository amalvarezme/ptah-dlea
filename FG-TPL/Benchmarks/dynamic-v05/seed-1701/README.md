# E2 | D0–D5 single-seed development pilot

**Synthetic reconstruction only.** The same 25 validation panels determine early
stopping and supply these diagnostics. The 100 reserved evaluation panels,
the shift family and real observations were not used. No significance,
forecasting or model-selection conclusion follows from this pilot.

## Observed movements and paired contrasts

![Magnitude distribution, largest rises and matched changes in error](comparison.svg)

The largest W8 rise was +2.460 pp. For this transition the Transformer
reconstructed +0.078 pp with D0 and +0.746 pp with D3, averaging the signed
predictions over all three applicable masks. The example was selected by
observed magnitude, not by error. It does not represent performance across
all abrupt rises.

The endpoint is **mean absolute error of adjacent changes** in percentage
points (pp). A mask contributes only when at least one endpoint is hidden.
Visible values stay unchanged. Average errors over applicable masks, then
transitions per panel, panels per family and the five families equally.
The 729 W4 and 255 W8 windows supply 2,187 and 1,785 transitions respectively.

| Encoder | D0 MAE | D3 MAE | Relative change | Panels lower | Geometric MSE change | Level MSE change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Conv W4 | 0.22578 | 0.22503 | −0.33% | 17/25 | −0.02% | −0.73% |
| Transformer W4 | 0.22441 | 0.22350 | −0.41% | 16/25 | −0.02% | −0.66% |
| Conv W8 | 0.23195 | 0.23078 | −0.50% | 13/25 | +0.33% | −1.71% |
| Transformer W8 | 0.24103 | 0.22921 | −4.90% | 20/25 | −3.50% | −8.54% |

D3 adds both penalties to D0. Its largest observed difference was for
Transformer W8; Conv W8 had a small increase in geometric error and therefore
shows a trade-off. D4 reflection and D5 mask balancing each lowered change MAE
in only one of four comparisons with D3. D1 and D2 are compared to D0, not
to each other. See [all 20 comparisons](contrasts.csv) and the
[visible-mean controls](validation.csv).

## Large and ordinary changes differ

For Transformer W8, training fixed the abrupt threshold at 0.68525 pp.
The small average advantage for ordinary changes does not extend to abrupt
events. Counts below are transitions, not independent replicates.

| Stratum | Changes | D0 change MAE (pp) | D3 change MAE (pp) |
| --- | ---: | ---: | ---: |
| Ordinary rises | 832 | 0.22292 | 0.21001 |
| Ordinary falls | 863 | 0.22916 | 0.21712 |
| Abrupt rises | 46 | 0.64113 | 0.64193 |
| Abrupt falls | 44 | 0.45777 | 0.46868 |

Means are recomputed on supported panels per stratum. In W4, none of the
12 fits had lower abrupt-rise MAE than the visible mean. At W8, eight did.
On abrupt falls all 12 did at each width. Direction agreement, signed
attenuation, mirrored sign gaps, synthetic onsets and common shocks are
in the [direction ledger](directions.csv). Its strata overlap; they are
not additive. [Mask diagnostics](mask-types.csv) use common-support
transitions, excluding W8 boundary edges that lack a mask type. W4 has
no both-hidden transition.

## Training and replay

![Fixed validation loss, with each selected epoch marked](curves.svg)

All 24 fits stopped by patience after 13–63 epochs (684 epochs and 42,667
updates in total). Selection used the earliest trained minimum of the
fixed-mask geometric validation MSE. The initial value was a diagnostic,
not eligible for retention. All retained checkpoints had lower fixed-mask
error than their initialization. Full process wall time was 131.30 seconds
with 299,968 KiB peak RSS, separate from the subsequent validation replay.

1. Target baseline `b07875b`, four CPU threads, [v05 design](../../../Design/dynamic.md).
   Each cell ran from scratch with seed 1701, the fixed validation generator
   seed 1702, Adam 0.001, batch 32, 80-epoch cap and patience eight. The
   [manifest](run.json) records hashes and environment. No v03 weights were
   reused. The optimizer-step hook counted updates without changing them.
2. [Training summary](summary.csv) and [epoch histories](history.csv)
   include best epochs, component losses and gradient norms, hidden counts
   and reflection counts. The first epoch reproduced the [timing probe](../epochs.csv).
   The cycle counts were checked for every complete D5 cycle.
3. Reload [numeric states](../../../Models/dynamic-v05-s1701/) by cell name
   with pickle disabled into a matching R0 encoder. All three stored
   fixed-mask validation scores were reproduced for every checkpoint.
   Use the training floor only for the robust diagnostic, never for
   checkpoint choice. The [panel ledger](validation-panels.csv) also
   includes the two no-fit controls.
4. The [W4](views-w4.npz) and [W8](views-w8.npz) arrays index `restored`
   by cell, window, mask start and position. The columns of `keys` are family,
   replica, simulated economy and first quarter. The last axis of
   `level_scores` holds geometric MSE, robust MSE, level MSE and MAE.
   `mirrored_gap` is positive-member minus negative-member absolute change
   error per edge. Mirrored views are diagnostic, not extra observations.

This is not the ten-seed experiment. Keep all reserved panels closed until
the evaluation plan and all candidate checkpoints are frozen.
