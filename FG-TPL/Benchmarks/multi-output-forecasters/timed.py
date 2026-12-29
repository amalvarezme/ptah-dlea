"""A test of the held-out differences on quarterly means, which allows errors shared by the economies of a quarter (rule L373).

Over the path, whose targets overlap, it also allows correlation in time up to three quarters.  At one quarter it takes the quarters as
uncorrelated; "one quarter, two lags" is a sensitivity added after the second reading of the judge (L376).

python timed.py      writes timed.json"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
TESTS = {"one quarter": ("one quarter", 0, 1), "path": ("path", 3, 4), "one quarter, two lags": ("one quarter", 2, 1)}  # view, lags, steps ahead


def series(a, b):
    """Mean difference of loss of a less b over the economies of each origin quarter; keys are "economy|quarter"."""
    out = {}
    for k in a.keys() & b.keys():
        if np.isfinite(a[k]) and np.isfinite(b[k]):
            out.setdefault(int(k.split("|")[1]), []).append(a[k] - b[k])
    return np.array([np.mean(out[q]) for q in sorted(out)])


def test(d, lags, ahead):
    """Diebold-Mariano statistic with Bartlett weights and the correction of Harvey, Leybourne and Newbold for `ahead` steps."""
    n, e = len(d), d - d.mean()
    v = (e @ e + 2 * sum((1 - j / (lags + 1)) * (e[j:] @ e[:-j]) for j in range(1, lags + 1))) / n
    t = d.mean() / np.sqrt(v / n) * np.sqrt((n + 1 - 2 * ahead + ahead * (ahead - 1) / n) / n)
    return {"quarters": n, "difference": float(d.mean()), "t": float(t), "p": float(2 * stats.t.sf(abs(t), n - 1))}


def holm(p):
    order, out, top = sorted(p, key=p.get), {}, 0
    for i, k in enumerate(order):
        top = max(top, min(1, (len(p) - i) * p[k]))
        out[k] = float(top)
    return out


def views():
    import accuracy as ac
    import modern as mo
    import psanh as ps

    s = json.loads((ps.STORE / "sister.json").read_text())
    y = s["outcomes"]
    e = ac.errors(ac.levels() | s["path"] | mo.levels("x"), y)
    one = {m: {k: v[0] for k, v in e[m].items()} for m in e if m not in s["one quarter"]} | {m: {k: abs(v - y[k][0]) for k, v in f.items() if k in y} for m, f in s["one quarter"].items()}
    names = ["PTAH", *s["path"], *mo.NAMES]
    return {v: {m: {k: float(np.mean(x)) for k, x in t[m].items()} for m in names} for v, t in ac.views(e, one).items()}


def main():
    out, seen = {}, views()
    for v, (view, lags, ahead) in TESTS.items():
        t = seen[view]
        got = {m: test(series(t["PTAH"], t[m]), lags, ahead) for m in t if m != "PTAH"}
        h = holm({m: g["p"] for m, g in got.items()})
        out[v] = {m: g | {"holm": h[m]} for m, g in got.items()}
    (HERE / "timed.json").write_text(json.dumps(out, indent=1) + "\n")
    for v, t in out.items():
        print(v)
        for m, g in t.items():
            print(f"  {m:18s} {g['quarters']:3d} {g['difference']:+.3f} t {g['t']:+.2f} p {g['p']:.4f} holm {g['holm']:.4f}")


if __name__ == "__main__":
    main()
