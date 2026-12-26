"""Do the trees help the transformer of PTAH, or is attention enough?  Rule in the task log (L230), fixed before running.

trees_added.py run    ten seeds of the transformer, as in PTAH and without hiding series, in the cache
trees_added.py read   writes trees_added.json"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import borrowed as b
import common as cm
import gate as g
import inputs as ip
import numpy as np
import psanh as ps
import uncertainty as un

SEEDS, STORE = range(10), b.STORE / "ten-seeds.npz"
WAYS = {"as in PTAH": {}, "no series hidden": {"hide": 0.}}


def run():
    from joblib import Parallel, delayed

    jobs = [(w, y, s) for y in b.YEARS[::-1] for w in WAYS for s in SEEDS]
    out = {w: np.full((len(SEEDS), *ip.data("D")["y"].shape), np.nan) for w in WAYS}
    for (w, y, s), (idx, v, _) in zip(jobs, Parallel(18)(delayed(b.job)(WAYS[w], y, s) for w, y, s in jobs)):
        out[w][s, idx] = v
    np.savez(STORE, **out)


def pairs():
    """(name, forecaster, its reference): what the trees add to each transformer, and what each transformer adds to the trees."""
    kinds = [f"{w}, {n} seeds" for w in WAYS for n in (3, 10)]
    return [("trees added", f"{k} and trees", k) for k in kinds] + [("transformer added", f"{k} and trees", "trees") for k in kinds]


def read():
    from scipy import stats

    p, z = g.panel(), np.load(STORE)
    f = {"trees": p["f"][:, 0]}
    for w in WAYS:
        v = z[w][:, p["keep"]]
        for n in (3, 10):
            f[f"{w}, {n} seeds"] = v[:n].mean(0)
            f[f"{w}, {n} seeds and trees"] = (v[:n].mean(0) + f["trees"]) / 2
    at = g.cells(p, un.sister())
    served = at["choice"] | at["held out"]
    out = {"largest distance of three seeds to the stored transformer": float(np.abs(f["as in PTAH, 3 seeds"] - p["f"][:, 1])[served].max())}
    err, due = {k: np.abs(v - p["y"]) for k, v in f.items()}, p["end"][:, None] + np.arange(1, cm.H + 1)
    for name, on in at.items():
        full = on.all(1)
        views = {"all": on, "one quarter": on & (np.arange(cm.H) == 0), **{f"h{j + 1}": on & (np.arange(cm.H) == j) for j in range(1, cm.H)}}
        o = out[name] = {"error": {k: {v: float(e[m].mean()) for v, m in views.items()} | {"path": float(e[full].mean())} for k, e in err.items()}, "differences": {}}
        for what, a, r in pairs():
            d = err[a] - err[r]
            row = o["differences"][f"{what}: {a} less {r}"] = {}
            for v, m in views.items():
                i, h = np.nonzero(m)
                row[v] = g.boot(lambda w, x=d[i, h]: (w @ x) / w.sum(), p["country"][i], due[i, h])
            row["path"] = g.boot(lambda w, x=d[full].mean(1): (w @ x) / w.sum(), p["country"][full], due[full, 0])
            for v, m, x in (("one quarter", on[:, 0], d[:, 0]), ("path", full, d.mean(1))):
                e = np.array([x[m & (p["country"] == c)].mean() for c in np.unique(p["country"][m])])
                row[v] |= {"wilcoxon": float(stats.wilcoxon(e).pvalue), "lower in": int((e < 0).sum()), "economies": len(e)}
        for what in ("trees added", "transformer added"):
            for v in ("one quarter", "path"):
                rows = [r for k, r in o["differences"].items() if k.startswith(what)]
                for r, q in zip(rows, ps.holm([r[v]["wilcoxon"] for r in rows])):
                    r[v]["holm"] = q
    return out


def show(out):
    print("three seeds repeat the stored ones:", out["largest distance of three seeds to the stored transformer"])
    for name in ("choice", "choice without 2020 and 2021", "held out"):
        print("\n" + name)
        for k, e in out[name]["error"].items():
            print(f"  {k:36s}", {v: round(x, 3) for v, x in e.items()})
        for k, r in out[name]["differences"].items():
            print(f"  {k}\n     ", {v: [round(x["value"], 3), *np.round(x["both"], 3).tolist()] for v, x in r.items()}, "| Holm", {v: (round(r[v]["holm"], 4), r[v]["lower in"]) for v in ("one quarter", "path")})


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run()
    else:
        out = read()
        (Path(__file__).resolve().parent / "trees_added.json").write_text(json.dumps(out, indent=1) + "\n")
        show(out)
