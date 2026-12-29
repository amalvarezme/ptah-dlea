# Which multi-output forecaster profits from the labour inputs?

Working notes, in the order in which the study was made; the first sections describe forecasters that were later replaced. For the main results of the paper see [`PTAH-DLEA`](../../../PTAH-DLEA/README.md).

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
- The real series listed by the authors of Chronos-2 include no labour collection; TabICLv2 was pre-trained on synthetic tables only.
- The nets are compact versions written here (32 units, three seeds averaged) with one setting each, not the published code; tuning was not explored.

Run from this folder, predictions in `.papersmith/cache/oe1-r05/multi-output`: `tables.py` (reference, ridge, trees; seconds), `nets.py` (ten minutes, 20 processes), `series.py sarima`, and `series.py chronos` and `tables.py tabicl` with an environment that has `chronos-forecasting` and `tabicl` (ten minutes). Then `score.py dev`, `choose.py`, `held.py`. `checks.py` reruns two nets and replaces the future with noise: no forecast changes.  `checks.py tabicl/x` does the same for TabICLv2.

## What the chosen forecaster uses, and how it compares with the reports

Exact Shapley values of the six groups of inputs for the mean of the three models (`shapley.py`): third-quarter origins of 2005-2025 (545 cases), 16 past windows per year as background, all 64 sets of groups. Economy, region, quarter, breaks and scale stay those of the case, so the base value differs by economy. The analysis (`explain.py`, results in `explain.json`) was fixed before any value was computed, with the change four quarters ahead as the main quantity; reports and earlier agreements were already known, so it is exploratory. The tests of groups and stability were added afterwards.

Share of the absolute contribution, four quarters ahead, 2012-2025:

| Economies | Total | Youth | Education | Participation | Employment | Long-term |
|---|---|---|---|---|---|---|
| All 28, equal weight | 0.34 | 0.09 | 0.24 | 0.09 | 0.11 | 0.13 |
| Balkans | 0.46 | 0.09 | 0.26 | 0.05 | 0.08 | 0.07 |
| Europe | 0.32 | 0.09 | 0.23 | 0.10 | 0.12 | 0.14 |
| Pacific Alliance | 0.36 | 0.08 | 0.25 | 0.10 | 0.11 | 0.11 |
| Other Latin America | 0.27 | 0.09 | 0.25 | 0.11 | 0.14 | 0.15 |

- The profile belongs to the economy rather than to the region: what is particular to an economy repeats in other years (correlation 0.63 between even and odd years, but 0.30 [0.08, 0.49] between 2012-2018 and 2019-2025, because neighbouring years resemble each other; `persistence.py`), while regions do not differ more than relabelled economies (p 0.17). Total unemployment weighs most in North Macedonia (0.49), Montenegro, Colombia and Germany (0.46), least in Finland (0.19), Sweden (0.20) and Uruguay (0.21).
- Two halves of the background give the same contributions with correlations of 0.79 to 0.92.

Agreement of contrasts between economies of the same origin year, data (SHAP) against what the reports state; correlation, 95% interval over economies:

| Four quarters ahead | All inputs | Without total unemployment |
|---|---|---|
| Recent, Claude (66 cases) | 0.32 [0.04, 0.54] | 0.10 [-0.14, 0.34] |
| Recent, GPT (66) | 0.21 [-0.09, 0.47] | 0.01 [-0.25, 0.27] |
| Recent, where both readers agree (66) | 0.22 [-0.10, 0.48] | 0.01 [-0.25, 0.27] |
| Historical, Claude (179) | 0.28 [0.07, 0.45] | 0.15 [-0.01, 0.27] |

- **Weaker than in the yearly ridge** (0.53, 0.48 and 0.42), and carried by total unemployment and employment. Over the mean of the four horizons the intervals exclude zero for recent Claude (0.29 [0.14, 0.44]) but not for GPT (0.15) or the historical set (0.08).
- A likely part of the reason: a stated direction says little about this forecaster. Its average effect is 0.21 points at most, so contributions vary with a standard deviation of 0.59 points and the report side with 0.13. In the biplot the report points stay close together.
- The joint plane keeps the forecast exactly, 0.83 of SHAP and 0.74 of the reports in the recent set (0.85 and 0.60 in the historical one). Inside the neighbourhood of `fig_joint_biplot.pdf` it keeps 0.77 and 0.52; in one other neighbourhood of a single reader the reports are not represented (negative).
- Contributions describe the forecaster, not causes, and the extra inputs do not make it more accurate (table above).

## Do the inputs that move the forecast also make it more accurate?

`value.py`, results in `value.json`. The squared error saved against the base value splits exactly into Shapley values computed from the same contributions, so each input has a share of the forecast and a share of the error saved. The rule was fixed before computing it (task log, L21). The column of the error it promises, what an input would save if the forecast were right on average, was added after the first results, because absolute values and squares give different shares even then. Four quarters ahead, 2012-2024, 340 cases, 28 economies.

| Input | Share of the forecast | Share of the error it promises to save | Share of the error saved | Squared error saved | Shortfall |
|---|---|---|---|---|---|
| Total | 0.36 | 0.44 | 0.71 | 0.21 [0.05, 0.41] | -0.10 [-0.18, -0.03] |
| Youth | 0.08 | 0.09 | 0.09 | 0.03 [-0.01, 0.07] | -0.03 [-0.06, -0.01] |
| Education | 0.26 | 0.33 | 0.50 | 0.15 [0.04, 0.28] | -0.08 [-0.18, -0.02] |
| Participation | 0.08 | 0.01 | -0.16 | -0.05 [-0.08, -0.02] | -0.06 [-0.09, -0.03] |
| Employment | 0.10 | 0.07 | -0.09 | -0.03 [-0.06, 0.01] | -0.07 [-0.12, -0.03] |
| Long-term | 0.12 | 0.06 | -0.05 | -0.01 [-0.05, 0.02] | -0.05 [-0.10, -0.02] |
| All but total | 0.64 [0.60, 0.67] | 0.56 [0.52, 0.60] | 0.29 [-1.67, 0.45] | 0.09 [-0.08, 0.29] | -0.30 [-0.49, -0.14] |

- The five extra inputs make 0.64 of the forecast and no established saving of error. They promise more than they give in both periods: -0.37 [-0.60, -0.17] in 2012-2021 and -0.10 [-0.19, -0.01] in 2022-2024.
- Participation adds error in both periods (-0.05 [-0.09, -0.02] and -0.04 [-0.08, -0.01]). Education saves error in 2012-2021 only.
- Shares of the error saved have wide intervals because the total saved is small against its uncertainty; 3.7% of the draws save nothing and leave no share. Read the squared error, not the ratio.
- Greece, North Macedonia and Serbia, where unemployment was high and falling, hold the saving of the extra inputs: 1.95, 1.32 and 1.04. In the other 25 economies they add error, 0.077 [0.011, 0.148] (selected after seeing the values). The median economy gains nothing (-0.01).
- What an economy's forecast uses repeats weakly in later years (0.27 [0.08, 0.44] between 2012-2021 and 2022-2025, p 0.01); how useful the extra inputs are to it is not shown to repeat (rank correlation 0.26 between 2012-2021 and 2022-2024, 28 economies).
- The three members have similar errors (0.722, 0.729 and 0.734 in 2012-2021) and explain their forecasts differently: the extra inputs make 0.84 of the forecast in the trees, 0.82 in TabICLv2 and 0.36 in TimeXer. Their shortfall is below zero in the trees (-0.47 [-0.83, -0.21]) and TabICLv2 (-0.70 [-1.07, -0.40]), and nearly so in TimeXer (-0.10 [-0.21, 0.00]). A small saving is seen only in TimeXer (0.12 [0.01, 0.26]). Added after the results of the mean.
- **The shortfall is not only general overshoot** (`overshoot.py`, added after the novelty screen asked for it). The whole forecast overshoots, by 0.58 [0.24, 1.03] of its promise. Beyond their part of that, the extra inputs fall short by a further 0.08 [0.03, 0.13] in 2012-2024, 0.08 [0.03, 0.14] in 2012-2021 and 0.05 [0.01, 0.10] in 2022-2024. In a joint regression of the outcome on the contributions, where one means right on average and zero means noise, total unemployment has a slope of 1.52 [1.12, 1.95] and the sum of the others -0.04 [-0.36, 0.31]. Taken one by one, education keeps a positive slope (1.20 [0.54, 2.29]).
- By member the excess is established in the trees (-0.06 [-0.11, -0.03]) and not in TabICLv2 (-0.03 [-0.07, 0.00]) or TimeXer (-0.03 [-0.09, 0.04]); in TimeXer the others keep a slope of 0.63 [0.24, 1.01].
- **What survives direct tests** (`direct.py`, added after a review of the draft). The excess above only says that the slope of the others is below that of the total, so the tests here are the slope of the others against one and their shortfall against zero, at every horizon, resampling economies and also economies and years together.

| 2012-2024 | One quarter | Two | Three | Four |
|---|---|---|---|---|
| Use of the other five | 0.63 | 0.70 | 0.67 | 0.64 |
| Slope of the other five | 0.32 [-0.09, 0.76] | 0.51 [0.15, 1.05] | 0.61 [0.29, 1.11] | -0.04 [-0.36, 0.31] |
| same, economies and years | [-0.33, 1.00] | [-0.14, 1.44] | [0.09, 1.47] | [-1.00, 0.67] |
| Shortfall, economies and years | [-0.14, 0.00] | [-0.38, 0.07] | [-0.71, 0.04] | -0.30 [-0.66, -0.05] |
| Squared error saved by the whole forecast, economies and years | [-0.06, 0.14] | [-0.12, 0.35] | [-0.25, 0.70] | [-0.23, 0.89] |

  Overshoot on the extra inputs is established at four quarters only, and there it needs the origins of 2019-2020 for the shortfall (without them [-0.40, 0.04]) but not for the slope (0.31, [-0.32, 0.87]). With third-quarter origins alone not even the whole forecast has an established saving against its base, so "no established saving" of an input says little. Keeping education with the total makes the slope of the other four negative (-0.80 [-1.47, -0.14]), but not with years resampled ([-2.22, 0.31]) nor in 2022-2024 (0.55).
- The split of the error is that of Borup et al. (2022, working paper 10.29338/wp2022-16; equation 22 in the first version, A.4 of the appendix in the current one) applied to given group contributions; the regression follows Joseph (2019, 1903.04209).
- An input can save error here and still be dispensable: education rates carry much of the total rate, and the models trained without the extra inputs are as accurate. This is value inside this forecaster, not value of the data.
- One quarter ahead no input has a saving clear of zero in 2012-2024; participation has a small one in 2012-2021 (0.01).

`shapley.py OUT trees|timexer|tabicl [YEAR ...]` takes about 90 minutes for TabICLv2 on this CPU, minutes for the others; then `explain.py` and `figure.py`.

## A forecaster that is an exact sum by input

`calibrate.py`, `additive.py`, `exact.py`, `exact_read.py` and `exact_checks.py`; rules in the task log (L25 to L28). Exploratory: every outcome had been used before.

- **Correcting contributions by their past worth does not help** (`calibrate.py`): path error -0.002 [-0.009, 0.005] in 2012-2021, and the joint slopes do not come closer to one at every horizon. Not adopted.
- **Trees that never join two groups of inputs are as accurate as free ones** (`additive.py`): path 0.000 [-0.010, 0.012] in 2012-2021 and 0.002 [-0.005, 0.009] in 2022-2025.
- **The exact forecaster** (`exact.py`) is the mean of TabICLv2 and TimeXer on the total rate only and those trees. The first two add to the part of the total alone, so the forecast is base + one part per group; the sum closes to 1e-15. The composition was chosen after the previous result and before reading its error.

| Mean absolute error | One quarter | Two | Three | Four | Path | Path minus it: economies; economies and years |
|---|---|---|---|---|---|---|
| Exact, 2012-2021 | 0.458 | 0.639 | 0.780 | 0.914 | 0.697 | |
| Mean of the full models | 0.464 | 0.637 | 0.788 | 0.911 | 0.700 | -0.003 [-0.015, 0.008]; [-0.022, 0.015] |
| Exact, 2022-2025 | 0.310 | 0.395 | 0.449 | 0.490 | 0.411 | |
| Mean of the full models | 0.311 | 0.395 | 0.448 | 0.504 | 0.415 | -0.003 [-0.016, 0.011]; [-0.025, 0.022] |

  Against the same mean on the total rate only it gains 0.009 one quarter ahead in 2012-2021 (economies and years [-0.017, -0.002]) and 0.001 [-0.012, 0.008] in 2022-2025.
- **What the parts say** (`exact_read.py`, all quarters, 2012-2025). The five inputs other than the total carry 0.35, 0.27, 0.27 and 0.29 of the weight. They save squared error with economies and years resampled at one, two and three quarters: 0.030 [0.011, 0.053], 0.039 [0.008, 0.074] and 0.054 [0.007, 0.107]; at four 0.083 [-0.001, 0.191]. Their joint slope is 1.13 [0.09, 2.58] at one quarter and is not distinguishable from zero or one later. In 2022-2025 the saving at one quarter is 0.013 [0.001, 0.026], with years resampled [-0.004, 0.033].
- Profiles repeat between 2012-2018 and 2019-2025: 0.47 [0.27, 0.64] at one quarter, 0.41 [0.05, 0.66] at four. Regions are not told apart from relabelled ones (p 0.12 and 0.06).
- **Against Shapley values computed afterwards** (`exact_checks.py posthoc`, same third-quarter origins): at four quarters the shortfall of the five inputs goes from -0.29 to -0.07, difference 0.23 [0.05, 0.45] with years resampled. Part of it is mechanical, since those inputs enter one member of three and weigh 0.27 instead of 0.64. The saving does not differ at any horizon.
- **Training again without a group** (`exact_checks.py retrain`, additive trees): only the five together (0.017 [0.005, 0.031]) and youth (0.011 [0.002, 0.020]) are missed, one quarter ahead in 2012-2021, not with years resampled nor in 2022-2025. Without the total nothing is lost, since the other rates carry it. A part describes this forecaster; it does not say that the input is irreplaceable.
- **Known parts** (`exact_checks.py known`, real windows and an invented target): both explanations recover the parts equally well (difference -0.001 [-0.003, 0.002] of the signal), and each gives a tenth of the weight to inputs that do nothing. With a product of two groups the additive form forecasts worse, 0.025 [0.006, 0.045].

### Which reasons hold

`sums.py`, `sums_parts.py`, `agreed.py`, `agreed_checks.py`, `joined.py`; rules in the task log (L29 to L33).

- **Other exact sums are as accurate** (`sums.py`): with a ridge in place of the trees the path error is 0.704 and 0.412 in the two periods, with every lag alone 0.702 and 0.410, against 0.697 and 0.411. Without the third member 0.705 and 0.429.
- **They do not give the same reasons** (`sums_parts.py`): the parts of the total correlate 0.97 to 1.00, youth 0.48 to 0.80, education 0.44 to 0.88, participation and employment 0.01 to 0.67.
- **Shared reasons** (`agreed.py`; the three sums give the part the same sign): 0.78, 0.97, 0.91 and 0.90 of the saving of the five inputs by horizon, with 0.68, 0.73, 0.75 and 0.79 of their size. Their joint slope is not established as higher, against what was expected.
- **Beyond size** (`judged.py`): with the shocks of economies and years, shared parts save 0.007 more than size explains as a mean of the horizons, [-0.005, 0.019], and 0.004 to 0.006 with four other draws of past origins. Not established. `agreed_checks.py` gives p values that ignore those shocks (0.0005 at two quarters) and should not be cited. On known targets, with the same size cuts for every input, inputs that act are 0.93 of the large shared parts and 0.75 of the other large ones; cuts by input gave a misleading 0.56 against 0.05.
- **How far unrestricted models join their inputs** (`joined.py`): what a sum of single effects misses, over the size of the movement, is 0.33 to 0.46 in the trees, 0.33 to 0.41 in TimeXer, 1.16 to 1.37 in TabICLv2 and 0.56 to 0.79 in their mean. It passes one when single effects miss by more than the forecast moves.

### After the review

`judged.py`, `profiles.py`, `own_inputs.py`; rules in the task log (L34 to L36).

- **What the inputs add is small.** Path error against the two members on the total only -0.009 [-0.016, -0.001], with years resampled [-0.021, 0.002]. The gain of 0.009 at one quarter in 2012-2021 was against a weaker comparator, the rate-only mean of three members; against the two members it is 0.003 [-0.001, 0.008].
- **The base is a poor forecast** (at four quarters its error is above no change by 0.108 [0.068, 0.163]), so part of the error saved by any input repairs it. Read the forecast as own history (base plus part of the total) plus five reasons. Against own history the five inputs lower the error at one quarter only, 0.013 [0.004, 0.022], with years resampled [0.001, 0.025], and only in 2012-2021. The savings of single inputs above are against the base.
- **The agreement of the sums on the total was mechanical**, as they share two members of three: in the third member alone it is 0.22 to 0.73. The weight of the total is likewise largely set by design.
- **Profiles among the five inputs last** (2012-2018 against 2019-2025, economies relabelled within regions): 0.53, 0.53, 0.52 and 0.42 by horizon. After removing how much the series of each economy change and how far they are from the panel 0.47, 0.50, 0.42 (p 0.0008 or less) and 0.26 (p 0.12). The three sums find the same profiles (0.51 to 0.83), and unrestricted families agree as well (0.30 to 0.85). With the total included the profiles do not repeat at two and three quarters.
- **Which inputs** (`own_inputs.py`, description): youth in Finland and Sweden, education in Greece and North Macedonia, participation in Turkey and Italy, employment in Uruguay and Peru.
- **Those profiles say nothing about what was learned** (`untrained.py`, L38). Random linear responses to the same series, equal for all economies, repeat as much: medians 0.57, 0.56, 0.54 and 0.48, and 0.64, 0.59, 0.55 and 0.65 of 200 draws reach the trained value. Untrained pairs also agree (0.71 to 0.73). After removing the untrained profile the three sums still share 0.24 to 0.76 (p 0.02 or less).
- **The economy as an input changes little** (`by_economy.py`): path error 0.001 [-0.002, 0.005], profiles 0.79 to 0.88 the same.

## Other ways to attribute, and how to draw them

`methods.py`, `methods_read.py`, `methods_figure.py`, `methods.json`; rule in L42; third-quarter origins of 2012-2025. Exploratory.

- **Between inputs an exact sum has one answer.** The path attribution (integrated gradients, in finite steps) of the additive trees equals the exact part to 3e-15. The equality is known for additive models (Result 1 of arXiv 2208.06096).
- **Unrestricted models have several.** Against Shapley values, the first of the five inputs is the same in 0.90 of the cases with the path in the trees, 0.78 in TimeXer, 0.58 with layer-wise relevance in TimeXer, and 0.67 to 0.72 when an input enters alone or is left out in TabICLv2.
- **Averaging methods does not help.** On a target with known parts the mean of the methods misses them as much as Shapley values: 0.0006 [0.0002, 0.0010] more in the trees and -0.0004 [-0.0015, 0.0007] in TimeXer, over a mean part of 0.146.
- **They are useful inside the own history.** Level, changes of the last year and older changes, by exact Shapley values of the three members: mean sizes at four quarters 0.36, 0.17 and 0.10 points, against 0.13 for the five inputs together. In TimeXer the path agrees with them by 0.96 to 0.97 for the level, 0.87 to 0.96 for the last year and 0.52 to 0.78 for the older changes. Relevance agrees as well, but its sum misses the forecast by 14%.
- **The older changes are the weak part**: the three members agree on them by 0.25 to 0.60 only.
- **Two linked planes read better than one** (`fig_methods_biplot.pdf`). Variance kept one quarter ahead: youth 0.97 against 0.43, education 0.83 against 0.36. Participation stays low (0.14 to 0.28), so the contrast by part goes beside the planes.
- **The opened history against outcomes** (`opened.py`, L45; 360 cases). Share of squared error saved, mean of horizons, economies and years resampled: level 0.070 [-0.012, 0.174], last year 0.041 [-0.172, 0.187], older 0.022 [-0.012, 0.058], five inputs 0.023 [-0.028, 0.065]. None is firm. Of 1000 untrained networks of the same size, 0.14, 0.01, 0.02 and 0.01 save as much. The level saves at three quarters, 0.123 [0.024, 0.255], and four, 0.187 [0.036, 0.394].
- **The level takes over**: its share against the last year goes from 0.38 to 0.66 between one and four quarters, 0.29 more [0.21, 0.36], in each of the three members. `fig_linked_biplots.pdf` is the figure proposed for r11.

## A hybrid explanation of the forecaster with six inputs

`hybrid.py`, `pieces.py`, `pieces_read.py`, `coupled_figure.py`; `hybrid.json`, `pieces.json`; rules in L51 and L52. The forecaster is the mean of the trees and TimeXer; 480 third-quarter origins, 2008-2025. Exploratory. Brackets resample economies and years unless stated.

- **Voting does not help.** Parts on whose sign five readings agree are not right more often than others of the same size: -0.014 [-0.080, 0.052] on a target with known parts.
- **Coupling by role does.** Shapley values divide the forecast between inputs, and the path (integrated gradients) and relevance divide each part into level, last year and older changes. Error against the exact nested Shapley values, over their mean size: TimeXer 0.37, against 0.43 for the path and 0.62 for relevance; trees 0.18 against 0.23. All differences exclude zero. Relevance adds nothing detectable to Shapley values with the path, -0.016 [-0.076, 0.026].
- **Relations.** The level lowers the forecast in 21 of 24 pairs of input and horizon in every reading. At four quarters: total -0.30 points for each standard deviation, low education -0.13, participation -0.05, youth -0.04, long-term -0.04. The observed changes show the same signs for the total, low education, youth and long-term, and the opposite ones for participation and employment. Last-year changes of the total, +0.10, and of low education, +0.07, raise it.
- **Reports.** Between economies of a year, the last-year parts go with what the reports state, 0.33 [0.15, 0.50], and without the total 0.26 [0.02, 0.45]; whole parts 0.30 and 0.09 [-0.15, 0.27]. The gain without the total, 0.175, holds over economies [0.053, 0.317] and not with years resampled [-0.016, 0.381]. It was compared after seeing the results.
- **Dates of the reports.** 221 of the 552 statements come from documents after September of the origin year, or undated. Without them the correlation is 0.17 [-0.02, 0.36], p 0.01, and without the total 0.14 [-0.08, 0.34], p 0.04 (reports exchanged within the year).
- **Figure.** `fig_coupled_biplots.pdf`: the last-year parts with the report points, the levels, and the contrast of two economies with the base included.

### After the review of r12

`after_review.py`; the review is in `docs/EXPLAINED-FORECAST-r12-REVIEW.md` of the workspace.

- **The coupling beats a rival with the same totals.** Against an equal correction of the same shape: trees 0.179 against 0.212, -0.033 [-0.042, -0.025]; TimeXer 0.369 against 0.391, -0.021 [-0.033, -0.011]. This is the fair comparison, because the raw shapes do not receive the totals of the reference.
- **Reports document the inputs, not the attribution.** Standardised last-year changes with no forecaster agree with them by 0.48 [0.32, 0.62], against 0.33 for the coupled parts; without the total 0.37 against 0.26.
- **The older piece is not free of the last year.** It is the distance of the three oldest quarters from the last value, so it contains the last-year change: correlation 0.65 with it in the total.

## Exact parts by quarterly changes, and their documents

`quarters.py run|known|budget`, `quarters_read.py`, `documented_figure.py`; `quarters.json`; rules in L59 and L60, fixed before computing. Each input is its last value and seven quarterly changes, so the older piece no longer holds the last-year change (correlation 0.29 in the total, 0.65 before). Brackets resample economies and years.

- **Same totals, three pieces.** Error over the mean size of the exact nested Shapley values. Trees: coupling 0.232, equal correction 0.296, -0.064 [-0.082, -0.050]. TimeXer: 0.353 and 0.377, -0.024 [-0.037, -0.013]; with the path only 0.295, so relevance makes it worse, +0.058 [0.028, 0.082].
- **Same cost, eight atoms, 54 cases.** Sampled nested Shapley values are better than the coupling: 0.146 against 0.442 in the trees (6,224 passes), 0.444 against 0.499 in TimeXer (1,017 passes, interval includes zero), and also better at 1 to 24 steps with exact totals. The coupling is not cheaper. The parts of r13 are the exact values.
- **Known parts.** Exact values of the trained models miss the parts of the target by 0.86 (trees) and 1.17 (TimeXer) of their size: they explain the model, not the target.
- **Relations at four quarters.** Level negative in seven readings for five of six inputs; 21 of 24 firm over the horizons. Last-year change: total +0.184 [0.144, 0.231], long-term -0.058 [-0.092, -0.033], employment -0.049 [-0.095, -0.030] are firm; low education +0.084 is not given by three readings of TimeXer.
- **Documents.** Of 1,470 last-year reasons, 336 have a report that states the movement, 263 one that states another, 871 none. Share of the weight documented 0.301, 0.092 [0.048, 0.144] above reports of other economies; dated up to September 0.163 and 0.042 [0.008, 0.080]. Weights without a forecaster give 0.085: reports document the inputs, not the attribution.
- **Accuracy**, stored under `accuracy`: path error minus SARIMA holds over economies and not with years resampled.

## Reports of the period of the reason

`documents_by_period.py`, `quote_periods.json`, `documents_by_period.json`; rule in L67, fixed before labelling. One annotator gave each of the 599 statements the quarters it describes, from the quote and its date only. A quote documents a last-year reason if it covers at least two of its four quarters.

- **Most quotes describe another period.** 201 statements cover the period; they agree with the data in 0.65, the rest in 0.52.
- **The gain is halved.** Documented share 0.12, 0.043 [0.006, 0.087] above reports of other economies (any period: 0.30 and 0.092). Without the total 0.021 [-0.003, 0.054]; 66 recent cases 0.063 [-0.012, 0.157]; dated up to September 0.017 [-0.006, 0.054]; no forecaster 0.043.

`autumn_corpus.py EVENT_TEXT_FOLDER` lists a corpus with one report per economy and year, all published after the third quarter: European Economic Forecast of autumn, ECLAC Preliminary Overview, and national reports in the gaps; for Peru 2024 and 2025 the chapter on economic activity of the central bank's December report. It covers the 480 cases (245 had a reading before); 421 were issued by December of the origin year. A search by words finds a dated sentence on total unemployment in 288 cases, employment in 274, participation in 73, and almost none on youth, education or long-term unemployment.

## One autumn report for each case, read by three models

`autumn_reading.py packets|read|score`, `autumn_record.py`, `documented_figure.py`; `autumn_reading.json`, `autumn_record.json`; rule in L70 and L71, fixed before any answer. Readers: claude-opus-5-6, gpt-6.3-astra, gemini-helium-medium; 480 cases and 20 decoys, no failures. A statement needs two readers and at least two of the four quarters of the reason.

- **H5 holds.** Documented share 0.291 [0.241, 0.339], 0.093 [0.058, 0.131] above reports of other economies; without the total 0.032 [0.009, 0.059]; each reader alone 0.097, 0.095, 0.082; 2008-2016 0.117, 2017-2025 0.071, both above zero. No forecaster: 0.071 [0.041, 0.104], so reports document the inputs and not the attribution.
- **Stricter statements.** Three or four quarters 0.086, observed only 0.048 [0.009, 0.091], issued by December 0.093, another period 0.015 [-0.002, 0.036].
- **Tables.** The mark `table` missed blocks of tables with many words: 0.12 to 0.23 of the quotes. Without them, a contrast added after scoring, 0.067 [0.025, 0.110].
- **Readers.** Kappa 0.92 to 0.95; quotes found in the text 0.91 to 0.99; no statement in the decoys.
- **Record.** Of 2,880 reasons 601 documented, 309 stated otherwise (73 opposite), 140 about another period, 1,768 not stated, 62 without data; 371 cases have one documented. Youth, long-term and low education, 0.47 of the weight, are almost never stated.

### Observed movements only, after the review of r14

`observed.py WORK`, `observed.json`, `documented_figure.py`; rule in L82, set after the review, so it describes and does not test. A document is a sentence about a movement that had already happened, given by two readers.

- **Record.** 293 reasons in 194 cases documented, 130 with a sentence that saw another movement, 182 with only an estimate for the year, 126 with only a table row.
- **H5 is a property of the reports.** Documented share 0.135; own minus others 0.048 [0.009, 0.091], economies of the same region 0.036 [0.002, 0.071], no forecaster 0.051 [0.016, 0.092], difference -0.003 [-0.020, 0.015]. Not established in 2017-2025 nor with reports issued by December.

## Do the relations depend on how the forecast is explained?

`robust.py run` (twelve processes), `robust_read.py`, `robust.json`; rule in L81, fixed before computing. Exact parts again with three other samples of past origins, a near replacement, the past of the same economy, and the origins of every quarter without season. The sample of `quarters.py` is reproduced to 4e-16.

- **18 of the 24 relations clear in both forecasters are firm**: levels of the total and low education at every horizon, of youth and long-term unemployment from two quarters on; last-year changes of employment from two quarters on and of long-term unemployment at four.
- **Not firm.** The level of participation turns positive with the near replacement at three quarters.
- **The whole forecast falls with the level of the total at every horizon once the season is removed**: -0.07, -0.14, -0.24, -0.30, all clear; outcomes -0.09, -0.18, -0.27, -0.36. With third quarters alone it does so only at three and four.
- **Within economies** the level part is negative, the whole forecast on the level alone is not clearly so; with the last-year change beside it, it is (below, after the review of r16).
- **The last-year change of the total** is positive in TimeXer in every reading and negative in the trees up to three quarters, except with the near replacement.

### After the review of r15

Readings added after seeing results, in `robust.json` (`recent rise, after the review of r15`, `beside, after scoring`) and `observed.json` (`by source`).

- **Both forecasters expect a recent rise to go on.** Whole forecast on the last-year change of the total, every quarter without season: trees +0.06, +0.16, +0.21, +0.30; TimeXer +0.12, +0.20, +0.26, +0.30, all clear; with the level in the same regression, the same. The parts of the three unemployment rates together are clear in both from three quarters on in the seven readings. The trees credit low education and TimeXer the total: always read the whole forecast before saying what a forecaster expects.
- **Reports by source**, observed sentences, own minus others: ECLAC and national 0.200 [0.127, 0.272], 99 cases; European Commission 0.009 [-0.025, 0.046], 381 cases.
- **`ltu12` is the share of the unemployed who are long-term**, not a rate.
- **Within economies** 17 of the 18 firm relations stay clear. Slopes of outcomes within economies are not evidence: random walks with the dates of the panel give -0.50 at four quarters.

### After the review of r16

- **Two measures of the reports**, `gains.statements` in `observed.json`: how often a report states an observed movement of the last year and how often that movement is the one of the data. Own minus others, on the same input: 0.219 [0.132, 0.310]; Commission 0.194 [0.106, 0.294]; ECLAC and national 0.251 [0.130, 0.388]; issued by December 0.247 [0.151, 0.353]. The documented share joins both measures and is not established by December nor in 2017-2025.
- **Slopes within economies** in the unit of the panel, `within economies` in `robust.json`: with level and last-year change together the whole forecast falls with the level within economies too, except in the trees at one quarter. Slopes standardised again after removing the means are not comparable with the pooled ones: the deviation of the level is 0.55 of that of the panel.

### X5: a linear forecaster as a third reader

`linear.py run`, `linear.py read`, `linear.json`; rule in L104, fixed before computing. A ridge on the features of the trees, with exact nested values in the readings of X2 and X3. Its sum misses the forecast by 3e-15.

- **It expects the same of level and recent rise.** Whole forecast, every quarter without season, both in one regression: level -0.06, -0.12, -0.18, -0.23, last-year change +0.06, +0.16, +0.26, +0.39, all clear. Within economies the last-year change is clear at the four horizons and the level at two and three quarters.
- **13 of the 18 firm relations are clear with the same sign in it, in every reading**: 12 of 14 levels (not the total at three and four quarters) and 1 of 4 last-year changes (the long-term share; employment is not).
- **It divides the rise as the trees do**: low education +0.26 at four quarters, the total -0.01.
- **It is the worse forecaster in 2012-2021**, path 0.771 against 0.706, difference -0.064 [-0.116, -0.024]; in 2022-2025 0.442 against 0.418, not established, -0.025 [-0.066, 0.015].

### After the review of r17

- **An error of ours in the statements.** An input without data carries the word `not_stated`, and the count of statements looked for `unknown`: two statements without data counted as wrong. 423 and not 425; own minus others 0.220 [0.133, 0.312] and not 0.219 [0.132, 0.310]. The documented share does not change.
- **The rule fixed before reading (L70, estimates and tables count) gives H5 too**, `statements, wider rule`: 0.187 [0.128, 0.250] over 898 compared; by December 0.189 [0.130, 0.255]; 2017-2025 0.119 [0.045, 0.203]; Commission 2017-2025 0.109 [0.043, 0.186].
- **The gain is smaller of late.** 2022-2025: observed 0.092 [-0.069, 0.240], wider 0.111 [-0.020, 0.239]. By year it is about zero in 2020 to 2022, when the economies moved together.
- **A test on new origins needs years**: about 15 with observed sentences and 8 with the wider rule, at the gain of 2017-2025 (`years of new origins for a test`).
- **A rival without reports**, the commonest movement in the data of the other economies of the year: the report is right 0.151 [0.028, 0.277] more often; not established for the Commission alone, 0.074 [-0.055, 0.215].
- **Level beside the past of the economy**, in `robust.json`: with the mean of the years before the origin in the regression, the level stays clear in both from two quarters on and that mean adds nothing clear. The forecasters respond to the level, not to the distance from what is usual.

## A person checks the quotes (X6)

`quote_check.py draw PACKETS SHEET.xlsx KEY.json`, `quote_check.py score SHEET.xlsx KEY.json [OUT.json]`; needs openpyxl. Rule in L111, fixed before drawing: 100 of the 423 statements with an observed sentence, seed 20261223, and 12 rows that are wrong on purpose (another economy or another input). The person sees the sentence with its context and answers five questions; the answers of the readers, the data and the forecast are not in the sheet. A quote is right when input and economy are right, the direction is that of the readers, it is observed and it covers two quarters or more. The check is used only if every row is answered and 10 of the 12 wrong rows are refused. The sheet and the key stay outside the repositories, because they hold passages of the reports.

Result, 26 December 2026 (`quote_check.json`, which keeps the answers without the passages). The reader is an author of the paper.

- **The rule is not met.** Right 0.46 [0.34, 0.59]; the lower end had to be 0.80. The 12 wrong rows were refused, so the check is usable.
- **The loss comes from the economy**, confirmed in 0.48 and in doubt in the other 52. None of those 52 passages names the country, which the title of the chapter or the heading of the section does. The sheet did not show it.
- **The other answers agree with the models**: input 1.00, direction 0.98, observed 1.00, two quarters or more 0.97. Without the rows in doubt 0.98 [0.93, 1.00] of 47 are right. Without the question on the economy, a figure added after seeing the answers, 0.95 [0.91, 0.98] of 100.
- **H5 with the direction given by the person**: 0.216 [0.077, 0.334] over 45 rows; with that of the models, over the 95 sampled rows that can be compared, 0.261 [0.168, 0.364].
- **Five rows differ**: PRT-2010 long-term, CHL-2023 total, MNE-2024 employment, AUT-2020 total, DEU-2008 total. The first was already a known doubt; the other four are now in `review_tables.DOUBT`. Without the 16 doubtful quotes the documented weight is 0.088 (0.094 with them).

## After the review of r18

- **A rival without reports, by period** (`observed.json`, "report minus the commonest movement in the data of the other economies, by period"). The gain over the guess "the same as the other economies" is 0.261 [0.081, 0.404] in 2008-2016 and is not established since: 0.046 [-0.088, 0.210] in 2017-2025 and -0.036 [-0.224, 0.157] in 2022-2025, with observed sentences; the rule fixed before reading says the same.
- **H5 without the years of common shocks.** In 2017-2025 without 2020 to 2022 it is 0.214 [0.077, 0.352] with observed sentences and 0.165 [0.080, 0.255] with the first rule. The years left out were chosen after seeing the values by year.
- **Level or distance** (`robust.json`, "level, last-year change and distance to the past mean together"). With the distance to the past mean beside it, the level keeps its slope at every horizon in both forecasters, -0.31 [-0.56, -0.23] and -0.30 [-0.50, -0.22] at four quarters: they do not answer to the distance alone.

## Is GDP worth a seventh input?

`gdp.py`, rule fixed before running (task log, L117). Quarterly real GDP of Eurostat and the World Bank, 27 of the 28 economies, four-quarter growth, as revised today. Path error of the forecaster minus that without GDP, economies resampled:

| Arm | 2012-2021 | 2022-2025 | 2012-2019 | 2020-2021 |
|---|---|---|---|---|
| GDP up to the origin | -0.024 [-0.040, -0.010] | +0.006 [-0.011, 0.025] | -0.010 [-0.023, 0.002] | -0.091 [-0.150, -0.041] |
| GDP one quarter late | +0.000 [-0.014, 0.013] | +0.006 [-0.009, 0.021] | -0.001 [-0.014, 0.011] | +0.008 [-0.036, 0.056] |
| GDP of another economy, 1 | -0.006 [-0.020, 0.008] | +0.006 [-0.012, 0.026] | +0.000 [-0.013, 0.014] | -0.037 [-0.079, 0.005] |
| GDP of another economy, 2 | -0.009 [-0.022, 0.003] | +0.016 [-0.003, 0.036] | -0.009 [-0.023, 0.002] | -0.012 [-0.061, 0.033] |

- **It stays out of the model.** The gain needs the GDP of the origin quarter, comes mostly from the pandemic and is not seen since 2022. With years resampled too, the gain of 2012-2021 is -0.024 [-0.057, 0.004].
- **It carries a sensible part.** Its exact value falls with growth in both members at the four horizons, -0.20 [-0.32, -0.12] and -0.24 [-0.37, -0.16] points for each standard deviation (4.1 points of growth) at four quarters, and takes 0.18 to 0.24 of the size of the parts. The second condition of the rule, for a sensitivity analysis, asked for no more than 0.005 of loss in both periods and 2022-2025 gives 0.006, so it is missed by a margin smaller than the noise.
- The arm without GDP reproduces the stored forecasts exactly.

## Beside PSANH, the hybrid of the sister paper

The sister paper is public as [arXiv:2612.42420](https://arxiv.org/abs/2612.42420).

`psanh.py`, rule fixed before running (task log, L120). Same 28 economies and outcomes, targets of 2023-2025, nine forecasters, Friedman and Wilcoxon tests by economy with Holm's correction. The code reproduces the figures published for PSANH.

| View | Trees and transformer | PSANH | Difference | Corrected p |
|---|---|---|---|---|
| One quarter, 336 forecasts | 0.307 | 0.300 | 0.007 [-0.012, 0.028] | 0.57 |
| Path, 252 | 0.405 | 0.399 | 0.006 [-0.018, 0.033] | 0.96 |
| Path, targets of 2012-2022, 971 origins | 0.677 | 0.637 | 0.040 [0.008, 0.076] | not tested |

Run: `psanh.py export SISTER` in the environment of that repository, which is only read; then `psanh.py run` (two minutes, 12 processes) and `psanh.py read`.

## Amount, confirmation and reports

`triad.py` reads stored parts only and writes `triad.json` (480 third-quarter cases). The amounts are the exact nested Shapley values. A reason is *confirmed* when the exact part and the path (integrated gradients) give one sign in the trees and in the transformer. Relevance in the transformer was tried as a fifth reading and left out by a rule fixed before computing (L129).

| Question, last-year parts four quarters ahead | Four readings | With relevance |
|---|---|---|
| Are confirmed parts more stable under five other fillings, at equal size? | +0.086 [0.021, 0.161] | +0.064 [-0.001, 0.132] |
| The same for the level | +0.084 [-0.008, 0.173] | +0.050 [-0.041, 0.136] |
| Against as many parts chosen by size | -0.074 [-0.125, -0.024] | -0.091 [-0.153, -0.033] |
| Sign with the own report beyond those of other economies | +0.148 [0.033, 0.275] | +0.192 [0.072, 0.334] |
| The same, confirmed minus other | +0.036 [-0.105, 0.193] | +0.103 [-0.045, 0.274] |

- **Dates.** Error of the last-year part placed in its quarters: path 0.583 in the trees (equal split 0.874) and 0.406 in the transformer (0.911). Relevance gives 0.696, not separated from an equal split, -0.215 [-0.559, 0.073].
- **Grades.** Confirmed and documented 151, confirmed only 1,263, documented only 142, open 1,324.
- The mark goes beside the size of a part, not in its place.

## Would a search by content find what the readers quoted?

`retrieval.py index|read`, `retrieval.json`; rule in L130, fixed before computing. The readers received whole reports chosen by economy and year, so no passage was searched for. Here 480 reports are cut into 6,515 passages of about 800 characters (median 12 for each report), and each of the 423 quotes is searched for with a question on its input.

| Passages kept | By words | By vectors | Both | By chance |
|---|---|---|---|---|
| First five of the report | 0.72 | 0.76 | 0.79 | 0.37 |
| First ten of the report | 0.94 | 0.98 | 0.97 | 0.73 |
| First ten of the whole index | 0.19 | 0.33 | 0.38 | |

Under the 0.90 fixed for the first five. The reading is therefore described as what it is, whole reports chosen by economy and date and read by language models, and not as retrieval-augmented generation.

## Are the inputs of PSANH worth adding?

`inputs.py run|read`, `inputs.json`; rule in L129, fixed before running. Path error of the forecaster minus that with the six inputs, economies and years resampled:

| Added series | 2012-2021 | 2022-2025 |
|---|---|---|
| Rate of 25 and over, labour force by education | +0.003 [-0.012, 0.018] | +0.004 [-0.012, 0.023] |
| Six worker flows | +0.008 [-0.014, 0.031] | +0.010 [-0.023, 0.044] |
| All ten | +0.022 [-0.003, 0.046] | +0.016 [-0.021, 0.049] |
| All ten, of another economy, 1 | +0.015 [-0.005, 0.036] | -0.003 [-0.027, 0.023] |
| All ten, of another economy, 2 | +0.008 [-0.015, 0.029] | +0.008 [-0.023, 0.050] |

None passes, so the six inputs stay. The flows exist for 21 of the 28 economies.

## Do the inputs of PSANH give a fuller explanation?

`wide.py run|last|export|read`, `wide.json`; rule in L140, fixed before running. Parts nest in three levels, group of PSANH > input > piece, so the inputs of a group add up to the exact value of that group. B adds the four series of ILOSTAT (28 economies), D all ten series.

| | Six inputs | B | D |
|---|---|---|---|
| Error, one quarter / four-quarter path, cells of the sister paper (PSANH 0.300 / 0.399) | 0.307 / 0.405 | 0.304 / 0.399 | 0.305 / 0.408 |
| Weight of the new inputs, four quarters ahead | | 0.132 [0.120, 0.146] | 0.254 [0.217, 0.295] |
| Minus the same inputs of another economy | | adults -0.026 [-0.046, -0.008], composition +0.018 [0.004, 0.033] | +0.026 [-0.018, 0.070] |
| Stable reasons, old inputs, last year | 0.612 | 0.624 | 0.625 |
| Weight confirmed, old inputs, last year | 0.624 | 0.599 | 0.583 |
| Weight documented, last year | 0.135 | 0.121 | 0.111 |

Error and reliability hold in both arms; the comparison with another economy holds in neither, so none is proposed. In D the three pairs of flows pass it one by one (job finding +0.048 [0.031, 0.068], inactivity +0.027 [0.008, 0.046], job loss +0.019 [0.004, 0.034]) and the rate of 25 and over fails it (-0.029 [-0.049, -0.012]); the rule asks for all of them together. Reading the flows alone would be a new rule.

**The same inputs do not bring the explanations closer.** In the three groups that all share, the rank correlation with the parts of PSANH changes by -0.011 [-0.055, 0.043] in B and 0.000 [-0.062, 0.066] in D, four quarters ahead. A likely reason (description, added after the reading) is what replaces an absent group: means in PSANH, past origins here. Four quarters ahead the parts of PSANH for own history and for participation with employment average +0.63 and -0.55 and offset each other (rank correlation -0.84); here they average +0.04 and +0.01. The sums of all parts correlate 0.37 to 0.41.

## PSANH explained with this method

`adopted.py export|run|read`, `adopted.json`; rule in L143, fixed before running. The adopted PSANH (half a network, half a SARIMA by economy) is refitted by its own code, read only; the refits repeat its stored forecasts within 0.00005 in the 14 years. Its parts use the inputs, past origins and pieces of `wide.py`, arm D. `wide.py rest|last` and `psanh.py` serve the text with 18 series.

| Question | Four quarters ahead | One quarter ahead |
|---|---|---|
| Correlation by group with this forecaster, same replacement | 0.324 [0.243, 0.402] | 0.290 [0.191, 0.385] |
| The same with the masks of PSANH | 0.211 [0.119, 0.304] | 0.281 [0.182, 0.377] |
| Difference | **0.113 [0.027, 0.198]** | 0.008 [-0.071, 0.075] |

So part of the disagreement between the two papers came from what replaces an absent group: for own history the correlation goes from -0.11 to 0.64. The rest does not: participation with employment stays at -0.02. PSANH gives those two inputs 0.45 of the weight against 0.09 here, but this is not reliance on them: see the tied inputs below.

Reasons with one sign in both forecasters are not documented more often (0.087 against 0.119, difference -0.032 [-0.086, 0.015]); the rule asked for more, so agreement between them is not read as support from the reports. Last-year reasons are stable in 0.487 of PSANH and 0.594 here (-0.107 [-0.159, -0.055]). Both methods agree on 0.991 of the weight in PSANH, which says little of a forecaster whose halves are close to linear.

## The forecaster of the text reads all 18 series

`full.py`, `full.json`, `full_psanh.json`; rule in L144. The rule of L140 had left the ten added series out; the author keeps them so that reasons can be compared with PSANH input by input. Eleven inputs in seven groups, 480 origins.

| | Six inputs | Eleven inputs |
|---|---|---|
| Error, one quarter / path (PSANH 0.300 / 0.399) | 0.307 / 0.405 | 0.305 / 0.408 |
| Gain in stability of confirmed last-year reasons, equal size | 0.086 [0.021, 0.161] | 0.077 [0.017, 0.143] |
| Firm relations | 16 of 48 | 21 of 88; 15 of the 16 remain |
| Last-year weight documented | 0.13 | 0.11 |

Still not established: more stable confirmed levels, and confirmed reasons that agree more with the reports than the others. Choosing by size still gives more stable reasons (0.075 [0.035, 0.115]).

### The reports, asked about the five new inputs

`asked.py`, `asked.json`, `asked_*.jsonl`; rule in L146. The three models read the 480 reports again: 2 of 2,400 last-year reasons are documented, both job losses of 2020 (Finland and the Netherlands). No statement in the 20 decoys.

The third set, on GDP growth and inflation: `asked.py read|score ... asked_growth`, `asked_growth.json`, `asked_growth_*.jsonl`; rule in L308, fixed before reading. The question is on the change of a growth rate, since that is the input.

- 232 of 960 reasons are documented, 105 on GDP and 127 on prices. No statement in the 20 decoys; kappa 0.79 to 0.81.
- Right for the own economy less for the others: 0.151 [0.078, 0.221]; prices 0.198 [0.100, 0.307]; GDP 0.101 [-0.006, 0.204], not established; 2022-2025 alone 0.070 [-0.061, 0.226], not established.
- Over the 13 inputs 527 reasons are documented, 0.151 of the last-year weight (`full.json`); over the 11 labor inputs, as before, 295 and 0.101.
- No person read these quotes, and some only call a rate low or subdued.
- `wide.answers()` gives the rows of the three sets to every reading.

`readers.py WORK`, `readers.json`: of the 527 documented reasons, the three models support 455 with a quote found in the text and two support 72. They read each report apart; no model reviewed the quotes of another.

## Every series hidden alike, and four draws of past origins

Rule in L159, fixed before running. In training each of the 18 series, the total rate included, is hidden whole with probability 0.15. Parts are the mean of four draws of 16 past origins, 64 in all.

| Command, in this order | Writes to the cache |
|---|---|
| `inputs.py run A B C D E1 E2` | `multi-output-inputs-equal`, forecasts |
| `wide.py last A D` | one-quarter forecasts of the last cuts |
| `adopted.py paths` | the further draws of PSANH, LSTNet and ridge |
| `HIDE=0 PARTS=multi-output-unhidden wide.py first` | the transformer trained with no series hidden, first draw |
| `wide.py run D E1`, `wide.py rest` | `multi-output-equal`, parts |
| `full.py`, `limits.py` | read only; `full.json`, `full_psanh.json`, `limits.json` |

Finished files are skipped, so a stopped run continues. `JOBS` sets the processes. The earlier training, which never hid the total rate, is repeated exactly with `SPARE_TOTAL=1 PARTS=multi-output-wide FORECASTS=multi-output-inputs`; `wide.json` is its reading and is kept as a record.

This training is the one of the text. The sections below that report 0.305 and 0.408 points, 21 firm relations, or 6.87 / 0.82 describe the earlier one.

| | Earlier | Now |
|---|---|---|
| Error, one quarter and path | 0.305, 0.408 | 0.309, 0.413 |
| Error added by the ten series, 2012-2021, economies resampled | 0.022 [0.005, 0.039] | 0.029 [0.013, 0.046] |
| Last-year reasons confirmed; stable at equal size | 0.45; 0.077 [0.017, 0.143] | 0.53; 0.095 [0.034, 0.160] |
| Level reasons confirmed; stable at equal size | 0.60; 0.051 [-0.017, 0.119] | 0.67; 0.095 [0.018, 0.172] |
| Largest reasons minus confirmed ones, stable, same number | 0.075 [0.035, 0.115] | 0.074 [0.033, 0.119] |
| Firm relations, level and last year | 16, 5 | 16, 13 |
| Firm in every forecaster that reads the input | 8, 0 | 8, 5 |
| Same and other replacement in PSANH, rank correlation | 0.324, 0.211 | 0.345, 0.230 |

- Chance (`limits.json`): both methods agree for 0.42 of the last-year reasons and 0.45 of the levels when the parts of one member are those of another economy; own minus that, 0.107 [0.075, 0.137] and 0.221 [0.190, 0.254].
- Past origins: two draws of 16 change the sign of 0.13 of the last-year reasons (0.03 of the weight), two halves of 64 that of 0.09 (0.01).
- With intervals for the 88 relations at once, none is clear in both members.
- Class of the model, rule of L159: the last year of the total has opposite clear signs in trees and transformer at one, two and three quarters, and the transformer keeps its sign when no series is hidden.
- The five new inputs weigh 0.27, against 0.24 with those of another economy: 0.033 [-0.009, 0.077].

## Checks of the third review

`contrast_checks.py` writes `contrast_checks.json` (rule in L175, results in L176). It repeats Table 5 before adding anything.

- Opposite signs of level and last year: 0.48, against 0.51 with the last-year part of another economy, so they are no finding.
- Confirmed reasons where both members give at least 0.01 points: 0.162 [0.070, 0.256] at equal size, against 0.095 for all. With that size made part of the mark, 0.045 [-0.013, 0.099]. When both also give one exact sign, 0.162 [-0.005, 0.347].
- Size cancelled inside an input: 0.24 to 0.53 among the three parts, 0.17 to 0.40 between the level and all the movement.
- Pairs with a confirmed and documented reason on both sides: 0.04 with reports issued by December, 0.06 with any.

## Relevance propagation and the relations inside economies

Rules in L163 and L168, results in L164, L166 and L169. `relevance.py run` (54 files in `multi-output-relevance/parts`, with the networks of the text: each repeats its stored path) and `relevance.py read` (`relevance.json`).

- Third method: it stays out of the mark. Among the last-year reasons that two methods confirm it adds 0.034 [-0.023, 0.097] to the stability, and the confirmed share falls from 0.53 to 0.38. Its dates (error 0.65) are better than an equal split (0.95) and worse than those of the path (0.37).
- Inside economies 28 of the 29 firm relations keep their sign, clear in both members. The whole forecast answers to a recent rise at every horizon and not clearly to the level: the parts of the levels lower it, and the base moves the other way.
- Weight of what the reports state (L168): the forecaster gives no more weight than one made without it, -0.009 [-0.026, 0.009], and 0.017 [-0.003, 0.037] with the wide rule.

## SARIMA, LSTNet and ridge explained with this method

`others.py export|run`, read by `full.py`; rules in L147 and L148. The refits repeat the stored forecasts. These forecasters are not independent of PSANH: SARIMA is one of its halves and LSTNet the core of the other. The module is not called `rivals.py` because `evidence-joint-biplot`, which other modules put first in the path, already has one.

| Four quarters ahead | Text | PSANH | SARIMA | LSTNet | Ridge |
|---|---|---|---|---|---|
| Firm relations, level and last year | 16, 5 | 24, 7 | 12, 0 | 27, 18 | 32, 22 |
| Also firm in the text, same sign | | 8, 1 | 3, 0 | 15, 0 | 12, 4 |
| Rank correlation by group with trees, transformer | 0.24 | 0.31, 0.17 | 0.39, 0.40 | 0.37, 0.16 | 0.31, 0.18 |
| Stable last-year reasons | 0.59 | 0.48 | 0.54 | 0.45 | 0.51 |
| Size of all parts / net change | 1.21 / 0.51 | 6.87 / 0.82 | 11.06 / 1.31 | 2.75 / 0.59 | 2.67 / 0.45 |

- Eight relations, all of levels, are firm in every forecaster that reads the input: total at two to four quarters, education at every horizon, youth at four.
- One year ahead the whole forecast falls with the level and rises with the recent change in all but SARIMA, whose intervals include zero.
- Where all agree on the sign of a last-year reason it is documented less (0.051 against 0.113, difference -0.062 [-0.110, -0.021]), and inside each input there is no difference (-0.018 [-0.057, 0.020]): it is a matter of which inputs they agree on.
- Tied inputs, seen after the results: unemployment = 1 - employment / participation. Replacing one of the three alone breaks the identity, and SARIMA, and PSANH through it, answers with large parts that cancel. Added as one part, the size falls to 1.59 and 2.17.

## Time order

`common.fold` cuts by the origin, outside and inside: a model of year Y is fitted on targets dated before Y, and its epochs or penalty are chosen by a model fitted on targets dated before Y-1 on the origins whose first target falls in Y-1. `tests/test_time_order.py` checks the dates of every year and that noise in place of everything after the cut changes no forecast. Until 2026-12-24 the inner choice validated on every target dated in Y-1, whose origins go back to Y-2; PSANH and its comparators did not. Forecasts, `quarters`, `robust`, `linear`, `observed`, `triad`, `psanh` and `inputs` were computed again. The other result files and the sections of this page above "Beside PSANH", except the forecasts themselves, belong to earlier drafts and keep the numbers of the old rule.

## TabICLv2, Chronos-2 and TSMixer beside PTAH

`modern.py`, `modern.json`; rule in L258, fixed before computing. Same origins, cut and 18 series as the other forecasters, one setting each, no fine-tuning, one family of eleven comparisons in each view.

| Mean absolute error, 2023-2025 | One quarter | Path | PTAH minus it, path, over economies | Path, total rate only |
|---|---|---|---|---|
| PSANH | 0.300 | 0.399 | 0.014 [-0.021, 0.048] | |
| TabICLv2 | 0.303 | 0.408 | 0.005 [-0.016, 0.028] | 0.411 |
| PTAH | 0.309 | 0.413 | | |
| TSMixer | 0.318 | 0.420 | -0.006 [-0.027, 0.012] | 0.409 |
| Chronos-2 | 0.313 | 0.455 | -0.041 [-0.117, 0.020] | 0.458 |

- None of the three is separated from PTAH in the held-out years after Holm. No verdict of the former eight comparisons changes with eleven.
- Paths up to 2022: PTAH minus TabICLv2 0.011 [-0.006, 0.031], Chronos-2 -0.057 [-0.097, -0.024], TSMixer -0.039 [-0.069, -0.015].
- The 18 series do not lower the error of any of the three by an established amount.
- Own limits at 5% and 95% (`modern.py tabicl-limits|chronos-limits`, `JOBS=5`, 13 minutes; rule in L263). Interval score, held out: PTAH 2.990, TabICLv2 2.736, Chronos-2 2.610; PTAH minus TabICLv2 0.254 [0.053, 0.460], minus Chronos-2 0.381 [-0.120, 0.729]. Up to 2022 neither is separated from PTAH, and at four quarters TabICLv2 held only 0.757 of the outcomes.
- TabICLv2 with the total rate alone has the lowest error at one quarter, 0.295, not separated from PTAH.
- Not blind: the first table of this file read the three with six inputs and another cut, and TabICLv2 was in the mean first adopted. PTAH kept the two members on which both explanation methods had been worked out.
- The real series listed by the authors of Chronos-2 include no labor collection; the M4 set may hold earlier macroeconomic series.

Run: `modern.py data` and `modern.py tsmixer` in the main environment (83 s); `modern.py tabicl` (`JOBS` sets the processes, 5 GB each; 15 minutes with six) and `modern.py chronos` in the environment with `tabicl` 2.2.1 and `chronos-forecasting` 3.0.0; then `modern.py read`. Do not run two `tabicl` at a time: memory runs out and the processes are killed.

`timed.py`, `timed.json`; rule in L373. Beside the paired tests over economies, the difference of loss is averaged over the economies of each held-out origin and its mean over the quarters (12 at one quarter, 9 over the path) is tested as in Diebold and Mariano, with Bartlett weights, the correction of Harvey, Leybourne and Newbold and Holm. PTAH is separated from persistence, the seasonal naive forecast and the local linear model at one quarter, and only from the seasonal naive forecast over the path.

`balance.py`, `balance.json` (rule in L275, main environment, five seconds): error with one output and with four, size, way of reaching four quarters and stable share of the last-year reasons on 350 shared cases (PTAH 0.606 [0.580, 0.630]). Frontier of size and error, in both views: PSANH, TSMixer, SARIMA. Frontier of path error and stable reasons: PTAH, PSANH.

## GDP and prices enter the forecaster (T123, T124)

The text now reports PTAH with 20 series: the 18 labor series and the year-on-year growth of GDP and of consumer prices, two inputs more (13) and one group more (8). Rules in L279 to L299. The two are kept for what they explain; no gain in accuracy is established. **Every section above describes the version with 18 series or an earlier one.** Its results are kept in `labor-only/`, under the same file names.

| | 18 series | 20 series |
|---|---|---|
| Error of PTAH, one quarter and path | 0.309, 0.413 | 0.302, 0.394 |
| PSANH, path | 0.399 | 0.421 |
| TabICLv2, path | 0.408 | 0.433 |
| Firm relations | 29 of 88 | 25 of 104 |
| Confirmed minus other last-year reasons, stable, equal size | 0.095 [0.034, 0.160] | 0.065 [0.026, 0.108] |
| Relations common to the forecasters that read the input | 13 | 9 |

- `panel_macro.py` builds the table with the two series; `macro.py` compares PTAH with and without them; `sister_macro.py` and `psanh.py export` refit the forecasters of the sister paper; `modern-beside.json` sets PTAH with 20 series beside the others with 18.
- `fast_nets.py` and `fast_trees.py` compute the same parts faster; their tests compare them with the plain code.
- `dlea_tabicl.py` explains TabICLv2 at the third quarter of 2024, four horizons, by the four estimators of the accuracy table.
- `sizes.py` counts parameters and `balance.py` joins size, error, outputs and stable reasons. It also gives the stable share of PTAH less that of each explained forecaster on the 350 shared cases (L316): PSANH 0.095 [0.055, 0.136], SARIMA 0.048 [-0.029, 0.126], Pooled LSTNet 0.158 [0.113, 0.200], Pooled ridge 0.060 [0.017, 0.101]. The advantage over SARIMA is not established.
- `inputs.py run Q`, `wide.py last Q` and `inputs.py read` (L316, L317): PTAH with GDP one quarter late. Held-out errors 0.306 at one quarter and 0.397 over the path, against 0.302 and 0.394; in the origins of 2020 and 2021 the delay costs 0.049 [0.009, 0.090]. Key "GDP one quarter late" of `inputs.json`.
- `wide.py whole Q` and `late_read.py` (L321), `late.json`: the reasons and relations with GDP one quarter late beside those with GDP on time.
- `economy.py` (L322, L324), `economy.json`, `causes.json`, `causes_*.jsonl`: slopes on the usual rate and on the distance to it, the response to a slowdown of GDP, and the quotes that name a cause (253 of 527).
- `outlook.py build|read` (L326, L330, L331, L335, L336), `outlook.json`: expected growth, sentiment, vacancies and institutions as further inputs (arms X, S, V, N, Z of `inputs.py`; a digit after the letter gives each economy the new series of another), and PTAH beside the April forecast of the IMF.
- `second.py packets|read|score|tables` (L329), `second.json`, `second_*.jsonl`: a second public document for 433 of the 480 cases. The first documents keep their quotes and marks.
- The reports were then asked about GDP growth and inflation; see the third set of questions below the second.
- Not repeated with 20 series: `robust.json`, `triad.json`, `linear.json`, `quarters.json` and the readings of the reports, which use no forecast.
- The heavy runs were made on Kaggle and Colab; a known case was repeated on each before using it.
- In quarters without a labor force survey the code of the sister paper also missed GDP and prices. `sister_macro.unsurveyed` puts them there and its models were refitted (T126). Both passes agree to 1e-5 on all windows, those 15 of 2014-2016 and 2022 included (`adopted.json`).
- Limits: revised data, not those known at each date; the lead of PTAH belongs to 2023-2025 and shrinks when the others keep 18 series.

## Local biplots and the map of every part

`local_biplots.py`, `local_biplots.json`, `documented_figure.py`; rule in L382, fixed before computing. The earlier planes were one global biplot for all the economies. These are the local biplots of [Pérez-Rosero et al. (2025)](https://doi.org/10.3390/computation13050116), with the settings of the companion study: UMAP, K-means on the layout, and one SVD biplot for each cluster, aligned to the layout, with its arrows at the centre of the cluster. The points are the parts of the 480 cases, four quarters ahead.

- **Last-year parts.** Three clusters in each of five seeds, adjusted Rand index 0.87 to 0.97. Mean sums -0.27, 0.07 and 0.44 points.
- **Levels.** Three clusters in four seeds, index 0.80 or more among them, and five in the other one.
- **Reading.** Inside a cluster, the part of an input and the position along its arrow correlate by 0.63 to 0.90 in 14 of 18 arrows; the other four are below 0.5 and are dashed in the figure.
- **`fig_parts_heat.pdf`**: every last-year part and every part of the levels of the 28 economies at 2024Q3.
