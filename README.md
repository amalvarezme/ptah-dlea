# PTAH and DLEA: explained unemployment forecasts for 28 economies

Code and stored results of the paper *Hybrid Unemployment
Forecasting and Explainability with Evidence from Public Reports*
([PDF](https://amalvarezme.github.io/ExplicableMLempleo/explained-forecasts.pdf)).

* **PTAH**, Pooled Tree-Attention Hybrid: the mean of boosted trees and a
  transformer. It forecasts the unemployment rate one to four quarters ahead.
* **DLEA**, Document-Linked Evidence and Attribution: nested Shapley parts,
  integrated gradients that confirm their sign, and quotes from public reports.

The parts explain the forecast. They do not identify causes of unemployment.

## Where to look

Everything of the paper is in `FG-TPL/Benchmarks/multi-output-forecasters/`
(called `M/` below) and `FG-TPL/Reports/`. Most scripts write their results to a JSON file of the same name.

| Content | Files |
|---|---|
| Main tables and figures, for a quick reading | `PTAH-DLEA/` |
| Members of PTAH, folds, and samples | `M/nets.py`, `M/common.py` |
| Accuracy, intervals, and ways of joining the members | `M/accuracy.py`, `M/uncertainty.py`, `M/gate.py`, `M/trees_added.py` |
| Nested parts, confirmed reasons, and relations | `M/shapley.py`, `M/pieces.py`, `M/full.py` |
| The same explanation in other forecasters | `M/adopted.py`, `M/others.py` |
| Reading of the reports by three language models | `M/autumn_reading.py`, `M/asked.py` |
| Precedents and share of attention | `M/structures.py`, `M/scores_checks.py`, `M/precedents.py` |
| Reports read and their links (Data File S1) | `FG-TPL/Reports/report_sources.csv` |
| Quotes and the record of each reader (Data File S2) | `FG-TPL/Reports/quote_review.csv` |

## What is not here

* The panel. ILOSTAT and Eurostat data are public in
  [hamiltonianEconomia](https://github.com/amalvarezme/hamiltonianEconomia/tree/ec84d4640b684625c37666adc53b4f289c8439fd/datasets/mixed-panel).
  The scripts read it, and the fitted models, from a local cache that is not
  stored, so they do not run from a fresh clone alone.
* The text of the reports. `report_sources.csv` gives the public address and
  the checksum of each one.

The quotes were checked word for word by a program. One author has read 100 of them, drawn at random; the full reading by a person is pending.

## License

Apache License 2.0; see [LICENSE](LICENSE). Quotes of public reports and values
from ILOSTAT and Eurostat are not covered and keep the terms of their owners;
see [NOTICE](NOTICE).

The repository was named `fg-tpl`; the folder and package names keep that
name, so that earlier links and results stay valid. The rest of this file
describes the earlier FG-TPL pilots, which the paper does not use.

---

# Earlier work: FG-TPL, r05 / v02 local implementation

This repository implements the E0–E3 pilot map. The [synthetic timing
probe](FG-TPL/Synthetic-timing.md) ran one epoch per CPU configuration.
The [first synthetic encoder pilot](FG-TPL/Synthetic-pilot.md) separately
trained four models with one seed and saved the best validation checkpoints.
Neither exercise measures geographic transfer or forecast improvement.
The pilot does not read the previous GCTF results. E4–E6 and the four-output forecast are outside
this pilot. Protocol v02 adds a rolling W8–H4 comparison in E5 for E5/E5g.
It does not change E0–E3, the original panel snapshot or the country folds.
The plan and inventory identify v02; the inventory checks its exact bytes.

## Local checks

Use the dedicated Python 3.12 CPU environment, not the forge or Hamiltonian
environment. Direct versions are in requirements-cpu.txt; this is not a
transitive lock file. Given the dependencies and setuptools already installed,
the local package is installed without dependency resolution:

    .venv/bin/python -m pip install --no-index --no-deps --no-build-isolation -e .
    .venv/bin/python -B -m FG_TPL_Benchmark
    .venv/bin/python -B -m FG_TPL_Benchmark --inventory ../..
    .venv/bin/python -B -m pytest -q -p no:cacheprovider -rs

The first module call only prints a plan. The optional inventory checks the
managed documents and reads the pinned ILOSTAT registry and split, not
Eurostat. Missing or changed inputs fail closed. No CLI option fits or writes.
The two notebooks document validation and planning only. No remote device or
remote invocation is supported by these checks.

For explicit retrospective inspection only, run this from the target root
with the target interpreter. It does not change either CLI default:

```python
from FG_TPL.panel import EUROSTAT_V02, load_checked_panel

panel = load_checked_panel("../..", auxiliary=EUROSTAT_V02)
print(panel.status, len(panel.break_keys))
```

The pinned local extract gives `retrospective_break_union 39`. This counts
distinct country–quarter break keys, not eligible forecasts. The exception
does not allow training, uploading or redistributing the lookup.

## Interfaces and boundaries

* [v05 dynamic variants](FG-TPL/Design/dynamic.md) implement the paired
  D0–D5 synthetic study. Print its 240-cell development plan using
  `.venv/bin/python -B -m FG_TPL_Benchmark.dynamic`. This does not fit a
  model or read a reserved panel.
* [v04 frozen replay](FG-TPL/Benchmarks/three-axis-v04/README.md): compare
  geometric, robust and economic reconstruction errors on the same 28
  v03 checkpoints. This does not train models or open the reserved panels.
* [R0–R5 synthetic design](FG-TPL/Design/regularization.md): no-fit preparation
  only. Print the paired matrix with
  `.venv/bin/python -B -m FG_TPL_Benchmark.regularization`. No launch option
  is provided. The original v02 plan and pilot remain separate.
* [E0 and E1](FG-TPL/Data-design.md): screen geographic and chronological
  partitions before using donors. The checked break union and first-release
  calendar are separate prerequisites; neither can be inferred from folds.
* [E2](FG-TPL/Representation-design.md): compare identity, ESN, masked
  convolution and a masked Transformer. The training API in
  FG_TPL_Benchmark/wiring.py takes training-only inner representations and
  resample indices, plus an independent early-stopping partition. The caller
  must check embargoes, split identities, training support and block construction.
  Only a separate fit approval permits the explicit authorization switch.
* [E3](FG-TPL/Selection-design.md): freeze the encoder and observed
  representatives. Query corrected windows, supply past-only donor blocks and
  development scales, and keep the audit outside threshold calibration.
  The optional B9 surrogate learns original training assignments only. Report
  its held-out fidelity separately. Do not use real labels for mismatch risk.
  A missing identity radius precludes the five-arm comparison in that space.
* After separate execution consent and a timing/memory check, the fixture
  function can exercise fixed synthetic reference histories, one reduced
  edit budget and untrained forward passes. It is deliberately not a medoid
  fit, a calibrated decision or a test library. Its optional writer permits
  only a new FG-TPL/Results/fixture.json. Both require explicit execution.
  The 2/2/3/4 minute stage limits are **ceilings for the future operator**,
  not timings. No CLI invokes the fixture. Plan and fixture provide no
  objective to optimize.
* The 200-case structural audit varies masks, widths, shifts, amplitudes and
  quota ties. It checks invariants only, without learning or testing the
  empirical hypotheses. The geographic/calendar bootstrap design, real
  availability evidence, optional external comparisons, trained fit paths
  and deployment still need validation before any wider campaign.
