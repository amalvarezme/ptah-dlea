"""Check of the attention scores (task log, L231): do they agree because one case has larger numbers in every series?  Writes scores_checks.json.

The size of what attention carries does not add up to one, so a case with large tokens rises in all its series at once,
and after removing the mean of each series its order repeats that of the means. Here every case is divided by its own sum first."""
import json
from pathlib import Path

import gate as g
import inputs as ip
import numpy as np
import structures as st
import uncertainty as un


def read():
    z, p = np.load(st.STORE / "structures.npz"), g.panel()
    rows, at, year = np.flatnonzero(p["keep"]), g.cells(p, un.sister()), (p["end"] + 1) // 4
    share = lambda v: v / v.sum(1, keepdims=True)  # noqa: E731
    # the total rate of the case, in case the score only follows it
    out = {}
    for name in ("choice", "choice without 2020 and 2021", "held out"):
        r = np.flatnonzero(at[name].any(1))
        co, end, yr = p["country"][r], p["end"][r], year[r]
        mid = lambda v: g.boot(lambda w: (w @ v) / w.sum(), co, end)  # noqa: E731
        o = out[name] = {"cases": len(r)}
        flat = {}
        for kind in ("cross", "carried", "change"):
            raw = [z[kind][s][rows][r] for s in range(3)]
            for how, f in (("as it is", lambda v: v), ("share of the case", share)):
                v = flat[kind, how] = [st.seasonless(f(a), yr) for a in raw]
                between = np.mean([st.ranked(v[a], v[b]) for a, b in ((0, 1), (0, 2), (1, 2))], 0)
                o[f"{kind}, {how}"] = {"between seeds": mid(between), "follows the mean of each series": float(np.mean([np.abs(st.ranked(v[s], np.stack([f(raw[s])[yr == y].mean(0) for y in yr]))).mean() for s in range(3)]))}
        for kind in ("cross", "carried"):
            for how in ("as it is", "share of the case"):
                a, e = flat[kind, how], flat["change", how]
                o[f"{kind}, {how}"]["with the effect"] = mid(np.mean([st.ranked(a[s], e[s]) for s in range(3)], 0))
                # the mean of three seeds is what would be shown; and an effect seen in other networks than the score
                o[f"{kind}, {how}"]["mean of the seeds with the mean effect"] = mid(st.ranked(np.mean(a, 0), np.mean(e, 0)))
                o[f"{kind}, {how}"]["with the effect in another seed"] = mid(np.mean([st.ranked(a[s], e[t]) for s in range(3) for t in range(3) if s != t], 0))
    return out


if __name__ == "__main__":
    out = read()
    (Path(__file__).resolve().parent / "scores_checks.json").write_text(json.dumps(out, indent=1) + "\n")
    for n, o in out.items():
        print(n, o.pop("cases"))
        for k, v in o.items():
            print("  ", f"{k:30s}", {a: (round(b, 2) if isinstance(b, float) else [round(b["value"], 2), *np.round(b["both"], 2).tolist()]) for a, b in v.items()})
