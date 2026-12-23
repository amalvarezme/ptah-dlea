# Documented causes of unemployment episodes, second pilot

`sample.json` and `source_rule.json` were committed before national reports were sought, and `declaration.json` before any annotation.
**Decision by the declared rule: go.** A check made after seeing the results argues against scaling up in this form (below).

| Criterion | Threshold | Observed |
|---|---|---|
| Episodes with a majority cause and a verified quote | at least 0.80 | 0.875 (49 of 56) |
| Fleiss kappa: Claude Opus 5.6, GPT Astra 6.3, Gemini Helium | at least 0.60 | 0.81 [0.70, 0.90] |
| Largest cause among labelled episodes | at most 0.50 | 0.47 (`general_activity`) |

- Pairwise kappa 0.75 to 0.85. All three give the same cause in 39 episodes. The 10 decoys were rejected by all; 99% to 100% of quotes verified.
- Direction of unemployment correct in 89% to 97% of the episodes that moved and had a stated direction.
- Six episodes have no cause from any provider, Colombia 2022Q1-2023Q4 among them.

## Not declared, found after the results

- `general_activity` and `labour_supply` hold 42 of the 49 labels. A recent and a historical episode of different economies share the
  cause in 37% of pairs, against 17% in the first pilot, so a match of labels says little about an analogy.
- Greece 2009Q4-2011Q3 is labelled `general_activity`. Packets hold only passages about the labour market; these say that activity
  contracted and not why, and the origin (the debt crisis) is told elsewhere in the reports.
- The pilots differ in sample, sources, passage selection and list of causes, so the gain in coverage cannot be credited to one change.

The labels are proximate causes stated in reports. They are not used in the paper.
