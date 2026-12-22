# Documented causes: contrast between providers

Same 66 packets, prompt and schema as `episode-causes-pilot`. `declaration.json` was committed before any answer of GPT Astra 6.3.

- Agreement of Claude Opus 5.6 and GPT Astra 6.3 on 56 episodes: kappa 0.67, 95% interval [0.52, 0.80]. The declared criterion (at least 0.60) is met by the point estimate; the interval includes lower values.
- Among the 39 episodes labelled by both, 31 have the same cause; `secondary` in `summary.json` gives the kappa.
- GPT Astra 6.3: 73% of episodes labelled, 96% of quotes verified, 10 of 10 decoys rejected, direction correct in 97% of the 31 moved episodes with a stated direction.
- `coverage` counts episodes where both give the same verified cause: 0.55.
- The no-go decision of the pilot stands. Gemini Helium is pending: the Gemini CLI has no active session.

Codex ran without tools, web search or personal instructions (`ask_codex`).
