# PTAH and DLEA: main results

Tables and figures of *Hybrid Unemployment Forecasting and Explainability with Evidence from Public Reports*
([PDF](https://amalvarezme.github.io/ExplicableMLempleo/explained-forecasts.pdf)), for a quick reading.

| File | Content |
|---|---|
| `Results/tables/accuracy.csv` | Error of the twelve forecasters in 2023-2025, ranks and corrected tests |
| `Results/tables/accuracy_by_period.csv` | Error by period |
| `Results/tables/reasons_and_reports.csv` | Stability of confirmed reasons and advantage of the own report, with 95% intervals |
| `Results/significance.json` | Each paired test of PTAH |
| `Results/significance_intervals.json` | Intervals behind the other hypotheses, copied from the stored readings |
| `Results/discussion.json` | Verdict on each hypothesis, with its evidence and its limits |
| `Experimental_AGREED.md` | Scope and criteria of the experiments, written after the runs |
| `figures/` | Figures of the paper |

`FG-TPL/Benchmarks/multi-output-forecasters/panel.py` writes the three tables, `significance.json` and the figures from the stored readings, and
`tests/test_panel.py` checks that they agree. The code is in that same folder. `FG-TPL` is the name of an earlier line of the
project, kept so that the links of the paper do not break.

## The method

![How PTAH forecasts and how DLEA explains each forecast](figures/fig_method.png)

## Two forecasts

![Forecasts of PTAH and PSANH for Germany and Cyprus from the third quarter of 2024, with the interval of PTAH](figures/fig_example.png)

## All the economies

![Local biplots of the explained cases, one for each cluster](figures/fig_documented_biplots.png)
