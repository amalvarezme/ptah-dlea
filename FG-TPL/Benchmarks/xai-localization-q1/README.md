# xai-localization-q1

Localization of margin drop, exact block Shapley and integrated gradients with **1-quarter blocks** (S4 of the FG-TPL gate-v2 plan).
With 2-quarter blocks (`../xai-baselines`) chance is about 0.83, so localization is nearly uninformative; here chance is the share of the six
candidate quarters (starts 1..6) that are planted event quarters.

- `declaration.json`: written before any computation (hypotheses, methods, seeds, block length 1, tests).
- `summary.json`, `shards.json`: written by `--execute` (per-seed per-set per-encoder hit rate, chance and mean (hit - chance); Wilcoxon and Holm statistics; the 2-quarter means from `../xai-baselines/summary.json` for reference, read not recomputed).
- Primary: per method and encoder, one-sided Wilcoxon over 25 seeds that the per-seed mean of (hit - chance) exceeds 0 on the shift set, Holm over 3 methods x 2 encoders. Calibration set secondary. Secondary contrasts: margin drop minus Shapley and minus IG (two-sided, paired per seed).
- Edit rule: the existing donor edit re-levels to the edited block's mean, an identity edit for one quarter. This run uses `repl = donor quarter - mean(donor window) + mean(episode window)`; see `_draw_phase_edits_window_anchored`.

Run (from `implementations/fg-tpl`):

    .venv/bin/python -B -m FG_TPL_Benchmark.xai_localization_q1 --output-dir FG-TPL/Benchmarks/xai-localization-q1 --workers 12 --execute
