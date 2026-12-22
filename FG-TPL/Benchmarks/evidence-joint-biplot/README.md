# One local biplot for SHAP, forecast and reports

Exploratory. It uses the stored readings of `evidence-rag-recent` (66 cases, 28 economies, two readers) and `evidence-rag-historical` (179 cases, 26 economies); no model was called. The design was chosen after looking at these data, so nothing here is a declared test.

## Construction
- **SHAP vector**: contribution of each of six inputs to the forecast change in unemployment, in points.
- **Report vector**: contribution that the same forecaster gives, on average over the origins already known, to an input that moved in the direction the reports state. An input that they do not state contributes zero. The data of the case do not enter.
- **Joint plane**: the horizontal is the sum of the contributions, so the forecast, minus the base value of its origin, is read without error for both vectors. Base values are close in 2022 to 2024 (-0.15 to -0.17) but not in 2008 to 2015 (-0.43 to 0.17), so forecasts of different origins share one scale only in the recent period. The vertical is the direction that keeps most of what the forecast leaves unexplained in both. The input axes are calibrated by least squares, one set for SHAP and reports, and they add up to the axis of the forecast.
- **Contrast**: the difference between two economies splits by input, for the data and for the reports.

## What the plane keeps (recent, both readers)
Share of variance read with one set of axes. A negative value means worse than the mean.

| Neighbourhood | Cases | Best plane of SHAP: SHAP / reports / forecast | Joint plane: SHAP / reports / forecast |
|---|---|---|---|
| all | 66 | 0.73 / 0.83 / 0.90 | 0.71 / 0.86 / 1 |
| similar forecasts, larger | 47 | 0.74 / -0.16 / 0.57 | 0.47 / 0.88 / 1 |
| similar forecasts, smaller | 18 | 0.73 / 0.18 / 0.78 | 0.68 / 0.70 / 1 |
| Balkans | 7 | 0.95 / -1.84 / 0.72 | 0.86 / 0.48 / 1 |
| Pacific Alliance | 7 | 0.92 / 0.79 / 0.22 | 0.86 / 0.94 / 1 |
| Europe | 49 | 0.67 / 0.88 / 0.92 | 0.64 / 0.90 / 1 |

- For economies left out of the fit, the joint plane keeps as much SHAP as the best plane: 0.59 and 0.59 (2008 to 2015: 0.70 and 0.71). With three neighbourhoods it keeps 0.63 (0.74). Against one global plane of the same kind the gain is 0.040 [-0.015, 0.124] (0.044 [0.004, 0.094]); against the best global plane of SHAP it is 0.039 [-0.025, 0.127] (0.031 [-0.015, 0.087]). The recent sample has two usable neighbourhoods; the third holds one case.
- The larger recent neighbourhood is the exception: the exact forecast costs 26 points of SHAP. The 38 cases of 2008 to 2015 and the recent Balkans lose about 8.
- In 2008 to 2015 the reports are read badly in two small sets: 0.23 (38 cases) and -0.29 (Balkans, 12 cases).
- Multiple factor analysis, which also gives each source its own point (`baselines.py`), keeps more SHAP than the joint plane in the larger recent neighbourhood (0.72 against 0.50, each source with its own axes) and similar shares elsewhere, but its forecast ranges from 0.11 to 0.98 by set, and one axis for both sources reads it with 0.06 to 0.89. The joint plane is exact by construction, so this shows what fixing the axis buys, not a test won.
- In the pooled sets the best plane of SHAP already reads both forecasts on one axis with 0.92 and 0.93. The exact axis matters inside neighbourhoods. Part of its poor reading of the reports comes from axes fitted on SHAP alone.
- The first version projected at right angles instead of calibrating the axes, and kept 0.60 of SHAP in all cases; that figure is superseded.

## Contrasts between economies of the same origin
| | Claude, recent | GPT, recent | Claude, historical |
|---|---|---|---|
| Correlation of forecast and reports | 0.46 [0.23, 0.64] | 0.43 [0.20, 0.62] | 0.38 [0.23, 0.50] |
| p, reports exchanged within the origin | 0.0005 | 0.0005 | 0.0005 |
| Same group of economies | 0.44 [0.18, 0.63] | 0.41 [0.16, 0.60] | 0.28 [0.03, 0.48] |
| Without total unemployment | 0.17 [-0.06, 0.37] | 0.12 [-0.12, 0.34] | 0.09 [-0.08, 0.26] |
| Ceiling: every direction as seen in the data | 0.73 [0.63, 0.81] | 0.73 [0.63, 0.81] | 0.61 [0.54, 0.68] |
| Correlation of outcome and forecast | 0.54 [0.33, 0.70] | 0.54 [0.33, 0.70] | 0.65 [0.56, 0.72] |
| Correlation of outcome and reports | 0.49 [0.26, 0.66] | 0.47 [0.23, 0.66] | 0.28 [0.18, 0.41] |
| The same, given the forecast | 0.33 [0.06, 0.55] | 0.32 [-0.00, 0.55] | 0.05 [-0.13, 0.24] |
| Distance to own reports, others minus own | 0.100 [0.057, 0.140] | 0.082 [0.039, 0.120] | 0.052 [0.034, 0.073] |
| The same without total unemployment | 0.012 [-0.001, 0.024] | 0.009 [-0.000, 0.019] | 0.009 [-0.004, 0.022] |
| Average with the reports, error minus that of the forecast | -0.031 [-0.098, 0.030] | -0.031 [-0.098, 0.031] | -0.016 [-0.133, 0.103] |

Intervals resample economies. The permutation, the ceiling, the row without total unemployment and the last row come from `checks.py`, asked for by the plausibility round. In the average with the forecast, own reports do better than swapped ones: -0.054, -0.047 and -0.023, intervals below zero.

## Rival planes on economies left out of the fit (`rivals.py`)
Share read of SHAP / reports / forecast, all with axes calibrated in the same way.

| Plane | 2022-2024, one | 2022-2024, three neighbourhoods | 2008-2015, one | 2008-2015, three |
|---|---|---|---|---|
| Joint | 0.59 / 0.85 / 1 | 0.63 / 0.84 / 1 | 0.70 / 0.71 / 1 | 0.74 / 0.66 / 1 |
| Best plane of SHAP | 0.60 / 0.88 / 0.89 | 0.58 / 0.27 / 0.74 | 0.72 / 0.72 / 0.93 | 0.76 / 0.45 / 0.81 |
| PCA of SHAP and reports together | 0.60 / 0.89 / 0.86 | 0.66 / 0.86 / 0.60 | 0.72 / 0.72 / 0.93 | 0.76 / 0.63 / 0.96 |
| Partial least squares on the forecast | 0.60 / 0.88 / 0.95 | 0.64 / 0.87 / 0.93 | 0.68 / 0.68 / 0.99 | 0.75 / 0.68 / 0.99 |
| Mean of the neighbourhood only | -- | 0.20 / -0.05 / 0.38 | -- | 0.22 / -0.73 / 0.45 |

Partial least squares is nearly as good. What the joint plane adds is an exact forecast axis, not more SHAP or reports. No intervals were computed here.

## Nonlinear forecaster (`rivals.py`, `trees_check.py`)
Boosted trees on the same inputs, one setting and no tuning, with exact Shapley values over the six groups of inputs. Correlation of forecast and report contrasts:

| | Claude, recent | GPT, recent | Claude, historical |
|---|---|---|---|
| All inputs | 0.53 [0.34, 0.68] | 0.48 [0.29, 0.63] | 0.42 [0.28, 0.53] |
| Without total unemployment | 0.44 [0.20, 0.61] | 0.39 [0.15, 0.59] | 0.32 [0.16, 0.45] |
| Without total unemployment and employment | 0.21 [-0.04, 0.47] | 0.02 [-0.20, 0.23] | -0.01 [-0.11, 0.11] |

- Three seeds of the background sample give the same picture.
- With trees the agreement extends to a second input, employment, to which the ridge gives little weight. It does not reach the other four.
- The trees were tried after the ridge failed this check, so the result is post hoc and needs a declared confirmation. The origin of 2025 has inputs and reports for 28 economies and was not used here.
- The joint plane keeps 0.76 of their SHAP values in 2022 to 2024 and 0.72 in 2008 to 2015. Their error is in `../annual-forecast-baselines`.

## Limits
- With the ridge, detectable agreement comes mostly from total unemployment. By input, only total agrees in the three readings; employment does in 2008 to 2015 (0.29 [0.08, 0.49]).
- Both vectors use the same forecaster, so a correctly read direction tends to produce agreement. The correlation measures how well reports document the inputs, not independent support for SHAP.
- What reports add to the outcome beyond the forecast is a hint in recent years only, and the reader may remember those years.
- Reports state youth and long-term unemployment in 11 to 15% of the cases and education almost never, so on those axes the segment between the two points mostly shows silence, not disagreement.
- Reports give directions, not sizes: report points fall on few positions.
- Averaging with the reports does not improve the forecast detectably.
- The report vector uses the coefficients of the forecaster. It does not validate SHAP.
- Where the plane keeps little SHAP, single inputs must be read from the contrast panel, which has no projection error. In the figure the axes of participation, employment and long-term unemployment are too short to read.

## Run
`PYTHONPATH=src .venv/bin/python -B FG-TPL/Benchmarks/evidence-joint-biplot/study.py` (and `baselines.py`, `checks.py`, `rivals.py`, `trees_check.py`), then `PYTHONPATH=src:../../paper/scripts .venv/bin/python -B FG-TPL/Benchmarks/evidence-joint-biplot/figure_joint.py`. The figure draws the smaller neighbourhood because its labels can be read; the pair in (b) is the one of the last origin with the largest forecast difference.
