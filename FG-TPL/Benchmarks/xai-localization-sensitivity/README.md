# xai-localization-sensitivity

Post hoc sensitivity of S6 (`../xai-localization-discriminative`), item S8 of the FG-TPL gate-v2 plan. S6 was itself declared after the S4 results were known;
this run was declared after the S6 results and the round-3 review were known. It is not an independent confirmation: it probes two arbitrary choices of the S6 ground truth.

Per method (margin drop, Shapley, integrated gradients, placebo), encoder and set (calibration, shift), `summary.json` reports:

- hit minus chance against the top-1, top-2 and top-3 discriminative quarters (chance = k / |candidates|); the top-2 values are recomputed and also read from S6 (`s6_top2_reference`);
- top-2 hit minus chance restricted to episodes whose rival medoid is the second-nearest one (the fallback rule "nearest_other_class" is dropped);
- the share of nominations on the onset quarter and on the quarter before it, next to the share a uniform nominee would put there (descriptive, not tested).

Panels, encoders, medoids, seeds 1701-1725, edit seeds, candidates and nominees are those of S6: `xai_localization_discriminative._run_seed` is called unchanged
(its row builder and set summarizer are swapped inside the worker), and neither S6 nor S4 modules are modified. Tests: one-sided exact Wilcoxon over 25 seeds that hit - chance > 0,
Holm over 3 methods x 2 encoders per ground truth, shift primary; margin drop vs Shapley/IG secondary.

- `declaration.json`: written before any computation. `summary.json`, `shards.json`: written by `--execute`.

Run (from `implementations/fg-tpl`):

    .venv/bin/python -B -m FG_TPL_Benchmark.xai_localization_sensitivity --output-dir FG-TPL/Benchmarks/xai-localization-sensitivity --workers 24 --execute
