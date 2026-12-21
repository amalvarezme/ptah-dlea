# xai-localization-discriminative

S6 of the FG-TPL gate-v2 plan, **added after the S4 results were known (post hoc)**. S4 (`../xai-localization-q1`) found all three methods far below
chance against the planted-event mask, because `simulation._shape_signal` excludes the onset step (age 0), which dominates the normalized window.

Ground truth here: per episode, the top-2 candidate quarters of |shape(true-class template) - shape(rival-medoid-class template)| at the episode's onset
(noiseless templates, same shape transform). Hit = nominee in the top-2; chance = 2/|candidates|. Also reported: hit against the event mask extended with the onset quarter.
Methods, sets, encoders, seeds, edit seeds, tests and the 1-quarter override are those of S4; `summary.json` carries the S4 event-mask results alongside (read, not recomputed).

- `declaration.json`: written before any computation. `summary.json`, `shards.json`: written by `--execute`.

Run (from `implementations/fg-tpl`):

    .venv/bin/python -B -m FG_TPL_Benchmark.xai_localization_discriminative --output-dir FG-TPL/Benchmarks/xai-localization-discriminative --workers 25 --execute
