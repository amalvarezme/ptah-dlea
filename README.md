# FG-TPL · r05 / v02 local implementation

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
