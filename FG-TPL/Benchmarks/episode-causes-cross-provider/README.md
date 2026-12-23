# Documented causes: contrast between providers

Same 66 packets, prompt and schema as `episode-causes-pilot`. `declaration.json` was committed before any answer of GPT Astra 6.3;
its Gemini Helium amendment was committed after the GPT result and before any Gemini answer.

| Pair, 56 episodes | Kappa [95% interval] | Same cause, of those both labelled |
|---|---|---|
| Claude Opus 5.6, GPT Astra 6.3 | 0.67 [0.52, 0.80] | 31 of 39 |
| Claude Opus 5.6, Gemini Helium | 0.80 [0.67, 0.91] | 35 of 41 |
| GPT Astra 6.3, Gemini Helium | 0.76 [0.62, 0.87] | 32 of 39 |

- The declared criterion (kappa with Claude Opus 5.6 at least 0.60) is met for both providers; the GPT interval includes lower values.
- Fleiss kappa of the three: 0.74 [0.63, 0.84]. Majority coverage: 0.71 (40 of 56). All three give the same cause in 29 episodes.
- Every provider rejected the 10 decoys. Quotes verified: 100%, 96% and 99% (Claude, GPT, Gemini).
- The no-go decision of the pilot stands. Agreement is not accuracy: all providers read the same passages.

GPT ran through Codex and Gemini (medium effort) through Antigravity, both without tools or personal instructions (`ask_codex`, `ask_agy`).
Any answer that used a tool would have been rejected.
