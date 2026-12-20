# E3: explanation, refusal and matched-coverage comparison

This unit implements equations (7)–(11), (13)–(15) and (20)–(25) of the
registered proposal bound by the target. It is not an experiment run, fit,
power estimate or authorization. It does not implement the later forecast
correction. All class comparisons are scoped to labelled synthetic panels.

## Frozen inputs

- `interventions.run_assay(x, assignment, source, *, seed, episode_key,
  length=1, budget=EditBudget(), scales=EditScales(), paired_order=False,
  surrogate=None, admissible=None)`: pass one deseasonalized history and an
  existing callable mapping such histories to original-model medoid labels.
  The callable owns the same normalization and embedding as the frozen
  assignment; return `None` for an undefined label. The engine passes copies.
  `source(start, length, rng)` supplies raw replacement values. Use
  `historical_source` with explicitly release-dated earlier, break-free
  training windows, or `gaussian_source` with already fitted conditional
  moments for the target fold. The caller owns donor fold admission,
  calendar/vintage cutoffs, survey segments and fitted scales. Supply any
  additional outcome-free support tests through `admissible`.
- Discovery chooses a candidate by original-model flip probability and its
  first compatible disjoint control by block index, without seeing
  confirmation flips. Placebo chooses uniformly among auditable discovery
  candidates. A frozen B9 surrogate supplies the incumbent label's score for
  a history and ranks blocks by its drop on the same candidates; the
  assay logs calls and always measures flips on the original predictor.
  `surrogate_agreement` reports fidelity counts from separate frozen label
  predictions. No surrogate fitting occurs here.
- Separate seeded streams are labelled discovery, gate, audit, placebo
  and comparators. The independent alignment stream is reserved. A fold/seed/
  episode composite identifier should be supplied as `episode_key`. Paired
  attempts match on signed left and right boundary edits, raw displacement
  and normalized displacement, all divided by positive development scales.
  Each contrast can use at most 64 jointly valid draw pairs by default,
  from 512 requests per block/phase. Calls are cached across overlapping
  comparator work; actual calls are exposed, not inferred from the budget.
  An undefined downstream assignment invalidates its matched contrast rather
  than counting as a non-flip or admitting a replacement chosen by outcome.
- In the strict two-quarter comparison, the original and reversed ordering
  of each two-distinct-value multiset must both be admissible and comparable;
  the reference averages the two equally. The same multiset contributes to
  both laws for each block. W=4 has no disjoint interior pair at length two.
  It can retain a separate one-quarter native assay. Phase reports expose
  attempted/valid draws, invalidity counts, valid matched draws, disagreement
  in edit distances and observed model calls.
- The comparator stream returns the mean flip probability under random valid
  blocks and the shortest admissible flip found within the finite search.
  A failed counterfactual search has no distance, not an infinite score.
  `geometry` supplies an exact radius-to-tie and all rival projections only
  in the centered unit identity–Euclidean setting. A finite radius is not
  a flip certificate; an original tie has no strict-winner radius.

## Decisions and evidence

Feed per-origin signals to `policies.score_episode(EpisodeSignals(...),
Thresholds(...))`. Only upstream exclusions shared by all arms belong in
`exclusions`; missing measurements are separate. Map original selected
`gate.ordered` to `faithfulness`, original placebo gate to `placebo`, paired
selected gate to `ordered` and `order` (the order excess), paired B9 gate to
`surrogate`, and `counterfactual.distance` to B10. The stability supplied by
the caller is measured on training-only aligned refits; this unit never
refits models. Signed fidelity stays signed. B7 matched requires finite
order support and uses exactly the B11 ordered draws. B11 adds the order
test and cannot accept more episodes at frozen thresholds.

Pass raw-arm score vectors (`None`/NaN for missing) and scored labels to
`evaluation.panel_evaluation(..., family="H1c" | "H1f",
data_kind="synthetic", seed=..., reps=...)`. Supply one reserved family
and window scale at a time; panel IDs denote independent generated panels.
Round requested quotas half up against the **raw** episode denominator,
then rank on the arm intersection, sharing cutoff-tie inclusion
fractionally. H1c requires all seven grid points. H1f publishes the separate
matched pair as well as the five-arm intersection; the latter needs contiguous
0.3, 0.4 and 0.5 support. A bootstrap redraw repeats entire panels, reranks
pairs and preserves the original coverage grid. The comparison is conditional
on frozen fits. Unsupported curves or intervals do not establish gains.

Use `pre_gate_audit` before rejection to record H1b; it gives the accepted
and refused terms on the same joint support. `audit_uncertainty` and
`order_uncertainty` accept paired redraw indices from the appropriate
resampling plan, including calendar and economy blocks on real observations.
`family_verdicts` preserves all five slots in each Holm family; H1f
decision gains come from the all-arm population, not the better-supported
pair. Native and diagnostic acceptance are separate. Label-free data can
inform pre-gate sensitivity and support but never establish mismatch risk.
