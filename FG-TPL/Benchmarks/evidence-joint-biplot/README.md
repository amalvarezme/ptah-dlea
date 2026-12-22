# One local biplot for SHAP, forecast and reports

Exploratory. It uses the stored readings of `evidence-rag-recent` (66 cases, 28 economies, two readers) and `evidence-rag-historical` (179 cases, 26 economies); no model was called. The design was chosen after looking at these data, so nothing here is a declared test.

## Construction
- **SHAP vector**: contribution of each of six inputs to the forecast change in unemployment, in points.
- **Report vector**: contribution that the same forecaster gives, on average over the origins already known, to an input that moved in the direction the reports state. An input that they do not state contributes zero. The data of the case do not enter.
- **Joint plane**: the horizontal is the sum of the contributions, so the forecast is read without error for both vectors. The vertical is the direction that keeps most of the rest of both. The axis of the forecast is the sum of the input axes.
- **Contrast**: the difference between two economies splits by input, for the data and for the reports.

## What the plane keeps (recent, both readers)
| Neighbourhood | Cases | Best plane of SHAP: SHAP / reports / forecast | Joint plane: SHAP / reports / forecast |
|---|---|---|---|
| all | 66 | 0.73 / 0.84 / 0.90 | 0.60 / 0.74 / 1 |
| similar forecasts, larger | 47 | 0.74 / 0.13 / 0.57 | 0.36 / 0.86 / 1 |
| similar forecasts, smaller | 18 | 0.73 / 0.64 / 0.78 | 0.62 / 0.65 / 1 |
| Balkans | 7 | 0.95 / 0.69 / 0.72 | 0.85 / 0.86 / 1 |
| Pacific Alliance | 7 | 0.92 / 0.82 / 0.22 | 0.84 / 0.88 / 1 |
| Europe | 49 | 0.67 / 0.89 / 0.92 | 0.48 / 0.88 / 1 |

The best plane of SHAP can lose the forecast and the reports inside a neighbourhood. The joint plane pays for them with SHAP variance, up to half of it in the larger neighbourhood. Planes of 7 cases fit easily. For economies left out of the fit, three neighbourhoods keep 0.56 of SHAP against 0.48 for one plane (historical 0.66 against 0.58).

## Contrasts between economies of the same origin
| | Claude, recent | GPT, recent | Claude, historical |
|---|---|---|---|
| Correlation of forecast and reports | 0.46 [0.23, 0.64] | 0.43 [0.20, 0.62] | 0.38 [0.23, 0.50] |
| Same group of economies | 0.44 [0.18, 0.63] | 0.41 [0.16, 0.60] | 0.28 [0.03, 0.49] |
| Correlation of outcome and reports | 0.50 [0.26, 0.66] | 0.48 [0.23, 0.66] | 0.28 [0.18, 0.41] |
| Distance to own reports, others minus own | 0.100 [0.057, 0.140] | 0.082 [0.039, 0.120] | 0.052 [0.034, 0.073] |
| The same without total unemployment | 0.012 [-0.001, 0.024] | 0.009 [-0.000, 0.019] | 0.009 [-0.004, 0.022] |
| Average with the reports, error minus that of the forecast | -0.031 [-0.098, 0.030] | -0.031 [-0.098, 0.031] | -0.016 [-0.133, 0.103] |

Intervals resample economies.

## Limits
- The agreement comes from total unemployment. Reports state youth and long-term unemployment in 11 to 15% of the cases and education almost never, so on those axes the segment between the two points mostly shows silence, not disagreement.
- Reports give directions, not sizes: report points fall on few positions.
- Averaging with the reports does not improve the forecast detectably.
- The report vector uses the coefficients of the forecaster. It does not validate SHAP.
- The larger neighbourhood keeps only 0.36 of SHAP in the joint plane; its figure would need the reading of single inputs from the contrast panel, which has no projection error.

## Run
`PYTHONPATH=src .venv/bin/python -B FG-TPL/Benchmarks/evidence-joint-biplot/study.py`, then `PYTHONPATH=src:../../paper/scripts .venv/bin/python -B FG-TPL/Benchmarks/evidence-joint-biplot/figure_joint.py`. The figure draws the smaller neighbourhood because its labels can be read; the pair in (b) is the one of the last origin with the largest forecast difference.
