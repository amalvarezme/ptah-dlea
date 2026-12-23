# Documented causes of unemployment episodes, third pilot (two levels)

`sample.json` and `source_rule.json` were committed before reports for these windows were sought, and `declaration.json` before any
annotation. **Decision by the declared rule: no-go**, because coverage missed its threshold by one episode.

| Criterion | Threshold | Combined label (declared) | Origin level alone (not declared as the test) |
|---|---|---|---|
| Episodes with a majority label and verified quotes | at least 0.80 | 0.786 (44 of 56) | 0.857 (48 of 56) |
| Fleiss kappa of three providers | at least 0.60 | 0.72 [0.61, 0.81] | 0.72 [0.61, 0.82] |
| Largest label | at most 0.50 | 0.32 (`labour_supply`) | 0.25 (`external_demand_trade`) |
| Chance match, recent against historical | at most 0.25 | 0.09 | 0.09 |

- Pairwise kappa of the combined label: 0.65 to 0.81. The 10 decoys were rejected by all; 98% to 100% of quotes verified.
- Of the 11 episodes without a label, 6 have a documented origin of the change in activity but no reason given for unemployment (both
  Colombian episodes among them), and 5 state that activity moved employment but not why activity changed.
- The origin column was computed for the levels declared as secondary; that it meets the four thresholds was seen after the results.
  It describes the economic context of an episode. It does not show what moved unemployment.

The labels are not used in the paper.
