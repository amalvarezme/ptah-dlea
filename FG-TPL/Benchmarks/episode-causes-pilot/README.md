# Documented causes of unemployment episodes (pilot)

`declaration.json` was committed before any annotation. **Decision: no-go**, because coverage missed its threshold by one episode.

| Criterion | Threshold | Observed |
|---|---|---|
| Episodes with a majority cause and a verified quote | at least 0.80 | 0.786 (44 of 56) |
| Fleiss kappa, three Claude runs | at least 0.60 | 0.83 [0.73, 0.92] |
| Largest cause among labelled episodes | at most 0.50 | 0.39 (`domestic_demand`) |

Controls: all 10 decoys rejected by every run; 98.7% to 100% of quotes found verbatim in the cited document; stated direction of
unemployment correct in 83% to 85% of the episodes that moved by more than 0.3 pp, and in 65% to 70% of all with a stated direction.

Limits: the three runs share a provider, so agreement is not accuracy. `domestic_demand` is close to a residual class. The missing
labels include Colombia 2023Q3-2025Q2, which has one short document. Labels are causes stated in reports, not expert judgments.

Passages of the reports are not stored here; `sources.json` lists the files and their checksums.

```
.venv/bin/python -B -m FG_TPL_Benchmark.episode_causes packets  --output-dir FG-TPL/Benchmarks/episode-causes-pilot
.venv/bin/python -B -m FG_TPL_Benchmark.episode_causes annotate --output-dir FG-TPL/Benchmarks/episode-causes-pilot --model claude-opus-5-6 --variant a
.venv/bin/python -B -m FG_TPL_Benchmark.episode_causes score    --output-dir FG-TPL/Benchmarks/episode-causes-pilot --annotators claude-opus-5-6-a claude-opus-5-6-b claude-sonnet-5-6-a
```
