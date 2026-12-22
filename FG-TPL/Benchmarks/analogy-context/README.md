# Do reported analogies share a documented economic context?

One test, declared in `declaration.json` (commit 99e7bfd) before any label of these windows. **Result: not supported.**

Labels are the documented origin of the change in economic activity, extracted from public reports by three language
models (Claude Opus 5.6, GPT Astra 6.3, Gemini Helium) and kept by majority with a verified quote. They are not expert
judgement, and they are not the cause of unemployment.

## Label quality: the four gates hold

| Gate | Threshold | Observed |
|---|---|---|
| Coverage (594 windows) | >= 0.80 | 0.887 |
| Fleiss kappa | >= 0.60 | 0.755 |
| Largest label | <= 0.50 | 0.290 |
| Chance match | <= 0.25 | 0.090 |

Each model rejected the 20 decoys.

## Primary contrasts

| Contrast | Reported | Refused | Controlled difference | 95% interval | Holm p |
|---|---|---|---|---|---|
| Three nearest historical windows | 0.085 (n = 90) | 0.085 (n = 132) | -0.001 | [-0.066, 0.076] | 0.99 |
| Prototype | 0 matches in 223 pairs | | uninformative by the declared rule | | |

The controlled difference has economy and quarter effects; intervals resample the 25 economies (4999 draws).

## Secondary (descriptive)

- No controls: 0.001 [-0.040, 0.046]. Quarter effects only: -0.004 [-0.054, 0.054].
- Nearest windows match no more often than random historical windows of other economies: -0.005 [-0.027, 0.016].
- Conjunctive rule (20 labelled reported episodes): controlled -0.001 [-0.087, 0.106].

## Reading

Neither the reporting rule nor proximity in window shape goes with a shared documented origin. The interval leaves
little room for a rise above about 0.08 in the match share; smaller effects are not excluded.
The three prototypes are Cyprus and Greece in 2011-2015, all labelled as a financial or debt crisis, an origin that no
evaluation episode received: a match with them was not possible with these labels.
The two periods also have different origins (energy and monetary conditions recently, external demand and
financial crisis historically), which lowers any match.

## Correction after the first scoring

The interval of the quarter-only secondary difference first had zero width: the bootstrap was given a single artificial
economy. It now resamples the economies and has a test. Only those secondary intervals and p-values changed; the
primary results and the decision are identical, and an independent least-squares fit gives the same coefficient.

## Limits

Agreement between models is not accuracy. Overlapping windows share documents. Colombia, Peru and Uruguay have no
evaluation episode. The number of national reports varies between windows.
