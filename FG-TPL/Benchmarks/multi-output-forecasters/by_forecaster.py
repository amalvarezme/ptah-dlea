"""Relations of the exact parts with the inputs, one forecaster at a time (review of r13, N2 and N3).

Five raw readings: exact parts and path in the trees, exact parts, path and relevance in TimeXer. The joined readings stay out because they contain the exact totals.
PYTHONPATH=../../../src python by_forecaster.py     writes by_forecaster.json"""
import json
from pathlib import Path

import common as cm
import hybrid as hy
import numpy as np
import quarters as qu
import quarters_read as qr

HERE, V, P = Path(__file__).resolve().parent, qr.V, qr.P[:2]


def slope(w, u, t):
    """Weighted slope of each column of t on u."""
    w = w / w.sum()
    return (w * u) @ t - (w @ u) * (w @ t), w @ u**2 - (w @ u) ** 2


def within(x, unit):
    """Each value less the mean of its economy."""
    return x - np.stack([x[unit == c].mean(0) for c in unit])


def table(q, d):
    co, year = d["country"][q["idx"]], d["end"][q["idx"]] // 4
    path = {m: qr.pieces(q[f"{m}_path{max(s)}"]) for m, s in (("trees", qu.TREE_STEPS), ("timexer", qu.NET_STEPS))}
    reads = {"trees": {"exact": q["trees_owen"], "path": path["trees"]}, "timexer": {"exact": q["timexer_owen"], "path": path["timexer"], "relevance": qr.pieces(q["timexer_lrp"])}}
    out = {}
    for p, z in enumerate(qr.moves(d, q["idx"])):
        z = (z - np.nanmean(z, 0)) / np.nanstd(z, 0)
        for j, v in enumerate(V):
            ok = ~np.isnan(z[:, j])
            u, c, y = z[ok, j], co[ok], year[ok]
            for name, r in reads.items():
                value = {k: np.divide(*slope(np.ones(len(u)), u, a[ok, j, p])) for k, a in r.items()}
                i = hy.interval(lambda w: np.divide(*slope(w, u, r["exact"][ok, j, p, 3])), c, y)
                every = [hy.interval(lambda w, h=h: np.divide(*slope(w, u, r["exact"][ok, j, p, h])), c, y)["both"] for h in range(3)] + [i["both"]]
                inside = hy.interval(lambda w: np.divide(*slope(w, within(u, c), within(r["exact"][ok, j, p, 3], c))), c, y)
                out.setdefault(P[p], {}).setdefault(v, {})[name] = {"slopes": {k: s.tolist() for k, s in value.items()}, "both": every, "within economies, four quarters": inside}
    return out


def agreement(t):
    """Relations, of 24 for each piece, in which the readings give one sign, and in which the intervals of both forecasters also leave zero out on that side."""
    out = {}
    for p, by in t.items():
        sign = {m: np.array([[np.sign([by[v][m]["slopes"][k][h] for k in by[v][m]["slopes"]]) for h in range(4)] for v in V]) for m in ("trees", "timexer")}
        same = {m: (s == s[..., :1]).all(-1) for m, s in sign.items()}
        clear = {m: np.array([[np.sign(lo) if lo * hi > 0 else 0 for lo, hi in by[v][m]["both"]] for v in V]) for m in sign}
        exact = sign["trees"][..., 0] == sign["timexer"][..., 0]
        out[p] = {"principles agree inside the trees": int(same["trees"].sum()), "principles agree inside TimeXer": int(same["timexer"].sum()), "exact parts of both forecasters agree": int(exact.sum()),
                  "all five readings agree": int((same["trees"] & same["timexer"] & exact).sum()), "clear in both forecasters with one sign": int((clear["trees"] * clear["timexer"] > 0).sum()),
                  "clear in both with opposite signs": int((clear["trees"] * clear["timexer"] < 0).sum())}
    return out


if __name__ == "__main__":
    t = table(qr.load(), cm.load())
    (HERE / "by_forecaster.json").write_text(json.dumps({"agreement, of 24": agreement(t), "relations": t}, indent=1))
