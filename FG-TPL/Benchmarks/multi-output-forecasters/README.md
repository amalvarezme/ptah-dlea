# Which multi-output forecaster profits from the labour inputs?

Exploratory. Target: change of the quarterly unemployment rate from the origin to each of the next four quarters. 28 economies, eight quarters of six groups of inputs (total, youth, education, participation, employment, long-term unemployment). For each year, models are trained on targets dated before it. Design choices use origins of 2012-2021 (1074); origins of 2022-2025 (447) were read once, after choosing. Those of 2022-2024 had been seen in earlier comparisons of other models, so they are not a clean test. Data are the latest vintage, not what was published at each date, and all inputs of the origin's quarter are taken as known.

Mean absolute error in points, averaged over the four horizons, each economy with equal weight. "Gain" is the error with all inputs minus the error with total unemployment only, 95% interval over economies.

| Model | 2012-2021, all inputs | rate only | Gain | 2022-2025, all inputs | rate only |
|---|---|---|---|---|---|
| **Mean of TabICLv2, trees and TimeXer (chosen)** | **0.700** | 0.703 | -0.003 [-0.017, 0.011] | **0.415** | 0.416 |
| TabICLv2, pre-trained on synthetic tables | 0.722 | 0.720 | 0.002 [-0.018, 0.022] | 0.448 | 0.429 |
| Boosted trees | 0.729 | 0.732 | -0.003 [-0.020, 0.015] | 0.431 | 0.430 |
| TimeXer | 0.734 | 0.724 | 0.010 [-0.010, 0.028] | 0.461 | 0.457 |
| iTransformer | 0.734 | -- | -- | not read | -- |
| LSTNet with economy embeddings | 0.754 | 0.740 | 0.014 [-0.004, 0.033] | 0.475 | 0.446 |
| TSMixer | 0.761 | 0.744 | 0.017 [0.002, 0.034] | not read | not read |
| Pooled ridge | 0.771 | 0.760 | 0.010 [-0.004, 0.024] | 0.442 | 0.449 |
| Chronos-2, no training | 0.769 | 0.780 | -0.011 [-0.037, 0.016] | 0.464 | 0.458 |
| SARIMA for each economy | -- | 0.790 | -- | -- | 0.460 |
| No change | -- | 0.873 | -- | -- | 0.527 |

- The chosen mean improves on SARIMA in both periods: -0.090 [-0.157, -0.028] and -0.045 [-0.084, -0.007]. Its error by horizon in 2022-2025 is 0.311, 0.395, 0.448 and 0.504, against 0.348, 0.437, 0.497 and 0.557.
- At four quarters its advantage is not established against SARIMA, ridge or no change in 2022-2025.
- **No model has a detectable gain from the extra inputs over the path.** Trees gain at one quarter in 2012-2021 (-0.019 [-0.038, -0.003]) and not in 2022-2025. In the chosen mean the inputs cost nothing measurable, unlike in the yearly ridge of `annual-forecast-baselines`.
- The gain of the chosen forecaster comes from combining models. Attributions to the extra inputs describe what it uses, not a source of accuracy.
- Learning the paths of all series together ("/m") does not help either. In Chronos-2, giving the other series as targets or as past covariates gives the same forecast.
- Pre-training data of Chronos-2 may include public labour series; TabICLv2 was pre-trained on synthetic tables only.
- The nets are compact versions written here (32 units, three seeds averaged) with one setting each, not the published code; tuning was not explored.

Run from this folder, predictions in `.papersmith/cache/oe1-r05/multi-output`: `tables.py` (reference, ridge, trees; seconds), `nets.py` (ten minutes, 20 processes), `series.py sarima`, and `series.py chronos` and `tables.py tabicl` with an environment that has `chronos-forecasting` and `tabicl` (ten minutes). Then `score.py dev`, `choose.py`, `held.py`. `checks.py` reruns two nets and replaces the future with noise: no forecast changes.
