# Full experiments of PTAH and DLEA: record of scope

**Status.** This record was written on 2027-01-01, after all the runs and with their results known. It is not a pre-registration and it approves nothing. It follows protocol v12 (`experiments-reliable-unemployment-analogies-and-four-quarter-corrections-v12.md`), which was itself written after the runs, and revision r19 of the proposal. Its file name only tells the tooling that this folder holds full experiments and not a pilot. No separate pilot is recorded here.

## What was compared

28 economies with quarterly data, 26 series and 480 public reports of 2008 to 2025. Models are trained only on targets dated before the year of the forecast. The held-out targets are those of 2023 to 2025: 336 forecasts of the next quarter and 252 paths of four quarters. The held-out years were known when the comparison was made, so it is not an independent test.

## Criteria of protocol v12

| Experiment | Hypothesis | Criterion |
|---|---|---|
| E0 | Precondition | No origin uses a later value, no target crosses a survey break, and every explained case has a report |
| E1 | H1 | Over the path, no corrected paired test separates PTAH from the best of the others, and PTAH is separated from persistence |
| E2 | H2 | Confirmed last-year reasons keep their sign more often than others of equal size, with an interval above zero |
| E3 | H3 | In both members and at every horizon, the slope on the level is below zero and the one on the last-year change is above zero |
| E4 | H4 | The documented share is larger with the weights of PTAH than with weights from the size of each change, with an interval above zero under the observed rule |
| E5 | H5 | Statements of the own report match the data more often than those of other reports, with an interval above zero |
| E6 | H2 and H3 in other forecasters | Descriptive |
| E7 | H1 and the added series | An established fall of the error over 2012 to 2021 without a rise over 2022 to 2025 |

## Where each result is

Tables are numbered as in the paper.

| Experiment | In this folder | In the paper | Not found |
|---|---|---|---|
| E1 | `Results/tables/accuracy.csv`, `accuracy_by_period.csv`, `Results/significance.json` | Tables 4, 5, 6, 20 and 22 | |
| E2 | `Results/tables/reasons_and_reports.csv`, `Results/significance_intervals.json` | Table 7 | |
| E3 | `Results/significance_intervals.json`, `figures/fig_relations.png` | Tables 9 and 10, Figure 11 | |
| E4 | `Results/tables/reasons_and_reports.csv` | Section 5.5, Table 24 | The own and the other share apart; the excess of one over the other is printed for each set of weights |
| E5 | `Results/tables/reasons_and_reports.csv`, `figures/fig_reports.png` | Section 5.5, Tables 13 and 24, Figure 13 | |
| E6 | | Tables 11 and 23 | The relations one by one for each forecaster, which the paper counts; TabICLv2 beyond one origin |
| E7 | Two rows of `Results/significance_intervals.json` | Section 5.2, Appendix D, Table 21 | Firm relations and stable reasons for every set of inputs; they are given for some sets only |

`Results/significance_intervals.json` was added with this record. It copies intervals already stored in `FG-TPL/Benchmarks/multi-output-forecasters/`, and no model was run for it.

## Still owed

Independent people have to check the quotes with the title of the chapter in view, analysts have to try the display, and the data known at each date have to replace the revised ones.
