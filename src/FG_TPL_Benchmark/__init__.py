"""Internal, non-inferential r05 pilot. Importing this package runs nothing."""

__benchmark__ = {
    "arms": {
        "B0": {"sections": ["2", "4"]},
        "B1": {"sections": ["4"]},
        "B2": {"sections": ["2", "4"]},
        "B3": {"sections": ["2", "4"]},
        "B4": {"sections": ["2", "4"]},
        "B5": {"sections": ["3", "4"]},
        "B6": {"sections": ["3", "4"]},
        "B7": {"sections": ["2", "3", "4"]},
        "placebo": {"sections": ["3", "4"]},
        "B7_matched": {"sections": ["4", "6.4"]},
        "B8": {"sections": ["6.1", "6.2"]},
        "B9": {"sections": ["3", "6.2"]},
        "B10": {"sections": ["3", "6.2"]},
        "B11": {"sections": ["4", "6.4"]},
    },
    "entry": {"module": "FG_TPL_Benchmark.benchmark", "function": "run"},
    "search": {},
    "distribution": {},
    "report": {
        "record": "fixture.json",
        "records": [
            "Results/fixture.json", "Results/timing.json", "Results/synthetic-timing.json",
            "Results/synthetic-pilot-v02/summary.json",
            "Results/synthetic-pilot-v02/history.csv",
            "Results/synthetic-pilot-v02/curves.svg",
        ],
        "renderers": ["verdict.render"],
        "conclusions": ["verdict.conclusion"],
        "conclusionEntry": "verdict.conclusions",
        "objectiveEntry": "verdict.objective",
        "figures": [],
        "dimensions": {"risk": "lower"},
        "components": {"terms": ["risk"]},
    },
}
