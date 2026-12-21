# FG-TPL Replication & Provenance Map (`r09` / `v09`)

**Independence declaration:** Every module, comparator, prototype fit, forecast, residual, and threshold in this repository is built independently from public primary-source specifications and synthetic development generators. Zero weights, forecasts, residuals, rankings, cluster labels, attributions, or eligibility lists are imported from any external unpublished model (`PSANH`/`OE2`). No real Eurostat-restricted data are uploaded, redistributed, or trained on. No sealed `shift` synthetic panel is accessed.

## 1. Proposal Equation → Code & Test Provenance

| Proposal Item (`r09`) | Module / Symbol | Test File |
|---|---|---|
| Eqs. (1)–(4) Preprocessing, shape, masked encoders | `src/FG_TPL/windows.py`, `src/FG_TPL/encoders.py` | `tests/test_encoders.py`, `tests/test_dynamic.py` |
| Eqs. (5)–(6) Observed medoids & two-nearest margin | `src/FG_TPL/prototypes.py` (`fit_observed`, `assign`) | `tests/test_prototypes.py` |
| Eqs. (7)–(8) Matched block perturbations & binary flip `F_{i,r}` | `src/FG_TPL/interventions.py` (`run_assay`, `paired_contrast`) | `tests/test_interventions.py` |
| Eqs. (9)–(11) Aligned bootstrap `B_i`, `B7` gate, coverage | `src/FG_TPL/prototypes.py`, `src/FG_TPL/policies.py` | `tests/test_policies.py`, `tests/test_invariants.py` |
| Eq. (12) Synthetic generators (`N0`, `N1`, `N2`, `discrete`, `hybrid`, sealed `shift`) | `src/FG_TPL/simulation.py` (`simulate_panel`) | `tests/test_synthetic.py` |
| Eqs. (13)–(15) Selective risk & pre-gate audit `H1b`/`H1c` | `src/FG_TPL/evaluation.py` (`mismatch`, `pre_gate_audit`) | `tests/test_evaluation.py` |
| Eqs. (18)–(19) Common-donor correction & path metrics | `src/FG_TPL/forecasting.py` (`donor_correction`, `path_metrics`) | `tests/test_r07_contracts.py` |
| Eqs. (20)–(25) Geometric reference & GCTF order ablation | `src/FG_TPL/geometry.py`, `src/FG_TPL/interventions.py` | `tests/test_geometry.py` |
| Eqs. (29)–(32), (36) Alignment moments & signed gain identity | `src/FG_TPL/forecasting.py` (`alignment_statistic`, `signed_gain_identity`) | `tests/test_r07_contracts.py` |
| Eq. (38) Coupled multi-horizon ridge (SPD Kronecker normal eq.) | `src/FG_TPL/forecasting.py` (`fit_coupled_horizon_ridge`) | `tests/test_r07_contracts.py` |
| Eq. (39) Directed source contributions & exposure floor `n_min` | `src/FG_TPL/forecasting.py` (`source_contributions_and_deletion`) | `tests/test_r07_contracts.py` |
| Eq. (40) Incumbent-anchored signed relative margin | `src/FG_TPL/margin_faithfulness.py` (`incumbent_margin`) | `tests/test_r09_contracts.py` |
| Eq. (41) Continuous margin-drop `ΔM_{i,r}` & resistance `R_i^M` | `src/FG_TPL/margin_faithfulness.py` (`margin_drop_contrast`, `continuous_resistance`) | `tests/test_r09_contracts.py` |
| Eq. (42) Gate `B7_margin+B5_M` & null-quantile threshold `τ_{ΔM}^{null}` | `src/FG_TPL/margin_faithfulness.py` (`b7_margin_decision`, `null_quantile_threshold`) | `tests/test_r09_contracts.py` |

## 2. Phase 5.7 Comparator Smoke Verification (`v09` E2 & E5)

All 13 declared comparators are implemented independently in [`src/FG_TPL/comparators.py`](src/FG_TPL/comparators.py) and verified on strictly synthetic development data via [`src/FG_TPL_Benchmark/phase57_comparators.py`](src/FG_TPL_Benchmark/phase57_comparators.py) (`FG-TPL/Benchmarks/phase57-comparators/summary.json`, `14.6 s` total):

| Experiment | Comparator | Track | Library / Implementation | Verification Status |
|---|---|---|---|---|
| E2 | `k-Shape` | Shape | `tslearn.clustering.KShape` → observed medoid | Smoke verified (`distortion = 1.4427`, `10.95 s`) |
| E2 | `UMAP+KMeans` | Shape | Training-only `umap.UMAP` + `sklearn.cluster.KMeans` → observed medoid | Smoke verified (`distortion = 0.9750`, `0.85 s`) |
| E2 | `Local-Biplot(PCA)` | Interpretive | Training-only `StandardScaler` + `sklearn.decomposition.PCA` | Smoke verified (`EVR = [0.269, 0.220]`, `0.001 s`) |
| E5 | `Seasonal-Naive` | U | `comparators.predict_seasonal_naive_changes` | Smoke verified (`path MAE = 0.4334`, `0.00 s`) |
| E5 | `Local-SARIMA(1,0,0)(1,0,0,4)` | U | `statsmodels.tsa.statespace.SARIMAX` | Smoke verified (`path MAE = 0.4329`, `0.95 s`) |
| E5 | `F0-Direct-Ridge` | U | `FG_TPL.forecasting.fit_f0_direct_ridge` (`44` params) | Smoke verified (`path MAE = 0.3712`, `0.00 s`) |
| E5 | `Coupled-Ridge(Eq.38)` | U | `FG_TPL.forecasting.fit_coupled_horizon_ridge` (`44` params) | Smoke verified (`path MAE = 0.3781`, `0.00 s`) |
| E5 | `ElasticNet` | U | `sklearn.linear_model.ElasticNet` (`44` params) | Smoke verified (`path MAE = 0.3661`, `0.002 s`) |
| E5 | `GP-RBF-Aniso` | U | `sklearn.gaussian_process.GaussianProcessRegressor` (`44` hyp.) | Smoke verified (`path MAE = 0.3609`, `0.83 s`) |
| E5 | `Shallow-MLP` | U | PyTorch `ShallowMLP` (`484` params) | Smoke verified (`path MAE = 0.3843`, `0.37 s`) |
| E5 | `Compact-N-HiTS` | U | PyTorch `CompactNHiTS`, pools `(4, 2, 1)` (`4,171` params) | Smoke verified (`path MAE = 0.3756`, `0.11 s`) |
| E5 | `Compact-TFT` | U | PyTorch `CompactTFT`, 1 GRU + GVS + 2 heads (`3,778` params) | Smoke verified (`path MAE = 0.3822`, `0.31 s`) |
| E5 | `Compact-iTransformer` | X | PyTorch `CompactITransformer`, 2L/2H, 1 token/var (`17,508` params) | Smoke verified (`path MAE = 0.4049`, `0.26 s`) |

**Smoke notes (not empirical claims):**
- All smoke checks ran on 1 seed (`1701`) and 20 epochs (neural models) solely to confirm interfaces, finiteness, parameter counts, and wall time.
- `UMAP` emitted a `FutureWarning` regarding `compatibility_layout`; pin `compatibility_layout=True` before confirmatory runs to freeze legacy 0.5.x behavior.
- In `Compact-N-HiTS`, `h2` and `h3` shared the same linear midpoint at `20` epochs (`[0.2884, 0.3884, 0.3884, 0.4373]`); verify full convergence under `v09`'s 80-epoch early-stopping schedule.

## 3. Bound Protocol & Proposal Digests

- Proposal: `proposals/research-concept-faithfulness-gated-temporal-prototype-learning-r09.md` (`d7e7774ad273e3dfe143bdd7fa7ea49e6b6ca310c36bec872c7617d7e1796813`)
- Protocol: `experiments/experiments-reliable-unemployment-analogies-and-four-quarter-corrections-v09.md` (`1629f26ea06fc3747ab13759f34e2becd6e5add738a413d2f77fc69f3f6f302a`)
