# E0 and E1: input boundaries

Revision: `research-concept-faithfulness-gated-temporal-prototype-learning-r05.md`.
Protocol: `experiments-reliable-unemployment-analogies-and-four-quarter-corrections-v02.md`.
This implementation is not permission to fit a model or evidence from a pilot.

## E0: distinguish the inventory from an admissible input

`FG_TPL.panel.load_inventory(workspace)` receives the **forge workspace root**
explicitly. It reads the registered local ILOSTAT CSV and v01 country folds,
checks both SHA-256 digests before parsing, and validates the preparation version,
row count, numeric/calendar key agreement, geographic roster and one-country-per-fold
assignment. The original CSV is not moved, copied or rewritten by the loader.
The native split field `label: group` describes geography. It is neither a
learning target nor evidence of a real episode class.

The default inventory is `provisional_ilostat_only`. For the v02 retrospective
screen, explicitly call `load_checked_panel(workspace, auxiliary=EUROSTAT_V02)`.
It returns `retrospective_break_union`, retains the licence decision
`overridden` and never grants permission to build a training donor bank.
The pin covers only the local Eurostat quarterly break lookup for MKD, MNE
and SRB. No coverage beyond the source extract is implied.

The loader checks the original panel and fold pins, the exact auxiliary roster
and digest, and the approved Smith entry (including scope, path and QC pointer).
The entry hash is SHA-256 of UTF-8 JSON with sorted keys and compact separators,
not of unrelated registry records. The QC and CSV hashes cover their original
bytes. A changed record or snapshot needs a new review, not a fallback to the
other path. Source: Eurostat EU Labour Force Survey. The authors normalized
quarter keys and combined flags; Eurostat is not responsible for these changes.
Local academic inspection only, without redistribution or training.

For a separately `allowed` source, the existing checked path still requires
a registered snapshot, digest and matching roster. Neither that check nor
a calendar pass authorizes a run. Both the default inventory and the scoped
override fail the input guard in `build_donor_bank`.

Ordinals are `4 * year + quarter - 1`. `make_partition` handles the registered
leave-one-country-out assignments, leave-one-stratum-out exclusions, a forward
calendar split, and separate shock tests. The regular 4/8-quarter grid is
nonoverlapping within a scale and anchors to its end. The four overlapping
in-shock windows (2020Q2–2021Q4), and the sole eight-quarter shock-and-recovery
window (through 2022Q1), never enter the corresponding training bank. The
forward fitted side embargoes the evaluation periods and the eight preceding
warm-up quarters (or the explicitly configured longer warm-up). Every training
candidate is checked against its history **and** seasonal input periods.
Inventory counts retain countries with no support rather than borrowing donors
or filling missing observations.

The seasonal transformation uses at least two full earlier annual cycles
inside one continuous survey segment. A gap, main or checked auxiliary flag
(including the first row), source switch, or missing required value rejects
the history. The shock evaluation uses a fixed pre-shock seasonal reference.
A calendar-only calculation is retrospective. `normalize` accepts a vector
or batch and a boolean visibility mask, as in Eq. (3): invisible entries do not
contribute to mean or norm and are set to zero. A visible-flat partial mask can
use the numerical floor; a complete flat history has no shape. The near-flat
cutoff parameter is a screening input, not selected on evaluation episodes.
The default numerical threshold is not the protocol's future training-derived
amplitude cutoff.

An origin-safe forecast additionally calls `require_origin_inputs` with
the full raw input and seasonal key set and externally verified first-release
records. It checks the historical value and survey against each archived record,
the quarter completion, and the record's publication time against the issue.
Missing, revised, premature or post-issue releases fail closed. This guard
does not reconstruct an archive or verify a callable predictor, forecast
checkpoint, calibration ledger or a mature four-lead donor path. The native
snapshot does not carry the required first-release evidence.

## E1: independent synthetic panels, not analysis results

`FG_TPL.simulation.simulate_panel(kind, seed=2711, countries=8, quarters=48)`
returns a whole panel and separate truth metadata. The optional fixed calendar,
strata, observation mask and survey-break mask reproduce a chosen schedule
without reading or fitting any empirical data. Defaults only provide small
illustrative schedules. The masks and time coordinates are supplied separately
from the raw adjusted-unemployment-like values; no missing values are imputed.
An implementation run never generates a panel at import time.

- N0 uses stationary autocorrelated noise around country levels. N1 adds a
  continuously distributed decay rate with no planted groups. N2 uses country
  seasons and shared-factor exposure without planting types. All three have
  `labels=None`.
- Discrete and shifted families preserve rapid recovery, slow recovery,
  persistence and relapse. They store the planted shape separately from
  seasonal and autoregressive nuisance, and mark the known decisive quarters
  before observation masks. Hybrid panels can mix a continuum with the
  discrete alternatives: `labels == -1` means **no class**, not a fifth
  class. Exclude those units from class-mismatch scoring.
- The withheld shift preserves those shape templates but adds a delayed second
  calendar shock and changes the sign of country loadings after a fixed
  regime boundary; `role="development"` is refused for that family. Distinct
  seed/role/family/replicate keys spawn separate shape, climate, innovation
  and observation streams. The full simulated panel, not one window or seed,
  is the independent unit.

Tiny fixtures verify the code and counterexamples only. They do not fit null
nuisances, calibrate size or power, use real data or test any scientific claim.
