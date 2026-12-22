# Evidence-checked explanations, historical prototype

Exploratory. 179 cases (economy and year, 2008 to 2015, 26 economies), targets end by 2016. The recent period was not read. One reading by one model.
The main measure was committed before the reading (`10018b4`, workspace `103916e`); `checks.py` was written after seeing the results.

| Measure | Result |
|---|---|
| Share of SHAP confirmed by own reports / others, same year | 0.237 / 0.167, gain 0.070 [0.034, 0.105] |
| Gain with tolerance 0.1 / 0.2 / 0.5 pp | 0.075 / 0.080 / 0.058, all intervals above zero |
| Own support with the SHAP weights of another case | 0.216 against 0.237, p 0.005 |
| Groups by SHAP profile, between minus within distance | 0.085, p 0.001; without long-term unemployment 0.050, p 0.022 |
| Profile distance between odd and even years, same / other economy | 0.185 / 0.262 |
| Support and forecast error, rank correlation | +0.18: support does not mark safer forecasts |
| Official projection found with both rates in one quote | 26 cases, all European; averaging does not lower the error (+0.007 [-0.139, 0.194]) |

Limits: 4 to 8 cases by economy; two Balkan economies and one in Other Latin America; reports hardly mention unemployment by education (1% of cases), which holds 25% of SHAP.

Steps: `python -m FG_TPL_Benchmark.evidence_rag cases`, `evidence_embed.py` on the GPU, then `packets`, `read`, `score`. Figure: `paper/scripts/figure_evidence.py`.
