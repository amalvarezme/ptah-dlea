"""Is the agreement of the nonlinear forecaster stable, and which inputs bring it?  Post hoc.  PYTHONPATH=src python trees_check.py

The seed changes the background sample of the Shapley values and the past origins that give the effect of each stated direction."""
import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import rivals as rv  # noqa: E402
import study as st  # noqa: E402

from FG_TPL_Benchmark import evidence_biplot as eb  # noqa: E402
from FG_TPL_Benchmark import evidence_rag as er  # noqa: E402

if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    rows, out, V = er.panel_rows(pd.read_csv(st.CACHE / "ilostat/panel.csv")), {}, list(er.VARIABLES)
    data = {s: [st.load(s, r) for r in st.STUDIES[s][2]] for s in st.STUDIES}
    jobs = [(s, int(e), seed) for s in data for e in sorted({c["end"] for c in data[s][0][0]}) for seed in range(3)]
    fits = Parallel(min(12, os.cpu_count() or 1))(delayed(rv.trees)(rows, [c["country"] for c in data[s][0][0] if c["end"] == e], e, seed) for s, e, seed in jobs)
    fits = dict(zip(jobs, fits))
    for s, readers in data.items():
        P = readers[0][0]
        co, end = np.array([c["country"] for c in P]), np.array([c["end"] for c in P])
        w = lambda a: a - np.array([a[end == t].mean(0) for t in end])  # noqa: B023,E731
        for reader, (_, said, _, _) in zip(st.STUDIES[s][2], readers):
            for seed in range(3):
                phi = np.array([fits[s, int(e), seed][1][c] for c, e in zip(co, end)])
                doc = np.array([eb.report_vector(q, fits[s, int(e), seed][2]) for q, e in zip(said, end)])
                r = {"all_inputs": range(6), "without_total": range(1, 6), "without_total_and_employment": [1, 2, 3, 5]}
                res = {k: st.boot_corr(w(phi[:, list(c)].sum(1)), w(doc[:, list(c)].sum(1)), co) for k, c in r.items()}
                if seed == 0:
                    res["by_input"] = {v: st.boot_corr(w(phi[:, k]), w(doc[:, k]), co) if w(doc[:, k]).std() > 1e-9 else None for k, v in enumerate(V)}
                    res["mean_effect_of_stated_direction"] = {v: {d: float(np.mean([fits[s, int(e), 0][2][v][d] for e in np.unique(end)])) for d in ("rise", "fall")} for v in V}
                out[f"{s} / {reader} / seed {seed}"] = res
    Path(__file__).with_name("trees_check.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out.items():
        print("##", k, *(f"\n  {a}: {json.dumps(json.loads(json.dumps(b), parse_float=lambda x: round(float(x), 2)))}" for a, b in v.items()))
