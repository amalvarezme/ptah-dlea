# Do the inputs beyond total unemployment help the yearly forecast?

Exploratory. Target: mean unemployment rate of the next calendar year minus the mean of the last four quarters. Origins: third quarter of 2008 to 2024, 393 cases, 28 economies, with or without reports. Mean absolute error in points; difference from `total_only` with a 95% interval that resamples economies.

| Model | 2008-2015 (180) | 2016-2021 (139) | 2022-2024 (74) | All (393) | All, minus total only |
|---|---|---|---|---|---|
| No change | 1.156 | 1.030 | 0.574 | 1.002 | 0.198 [0.071, 0.350] |
| SARIMA for each economy | 0.961 | 0.758 | 0.472 | 0.797 | -0.008 [-0.068, 0.048] |
| Pooled ridge, total unemployment only | 0.935 | 0.833 | 0.433 | 0.804 | -- |
| Pooled ridge, six inputs (the one with SHAP values and reports) | 0.972 | 0.924 | 0.525 | 0.871 | 0.067 [0.019, 0.115] |
| The same, penalty chosen on left-out years | 0.971 | 0.913 | 0.503 | 0.862 | 0.058 [0.012, 0.104] |
| The same, own penalty for the extra inputs | 0.982 | 0.917 | 0.433 | 0.856 | 0.051 [0.015, 0.086] |
| Boosted trees, six inputs | 0.956 | 0.923 | 0.455 | 0.850 | 0.046 [-0.024, 0.115] |

- No model with six inputs improves on total unemployment alone. The loss is detectable for the three ridges and not for the trees. Without the origins of 2019 and 2020 it keeps its sign, but no interval excludes zero.
- When the extra inputs can be left out, past data leave them out for 2022, 2023 and 2024.
- The SHAP values of the six-input ridge therefore describe that model. The part they give to youth, education, participation, employment and long-term unemployment does not correspond to a gain in accuracy.
- Total unemployment only and SARIMA have errors that this sample does not tell apart.

Inputs are changes over four quarters at several lags and the level of total unemployment; other transformations were not tried.

Run: `PYTHONPATH=src .venv/bin/python -B FG-TPL/Benchmarks/annual-forecast-baselines/compare.py` (seconds, one process for each origin year).
