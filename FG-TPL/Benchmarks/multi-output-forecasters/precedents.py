"""Precedents and attention shares of the manuscript: the two forecasts of the example, the reports of the precedents and
the agreement of the shares with the Shapley parts.  Reads the cache of structures.py and writes precedents.json."""
import json
from pathlib import Path

import gate as g
import inputs as ip
import numpy as np
import structures as st
import uncertainty as un
import wide as wd

HERE, LATE = Path(__file__).resolve().parent, 2023


def shares(v):
    return v / v.sum(-1, keepdims=True)


def quarter(e):
    return f"{e // 4}Q{e % 4 + 1}"


def by_input(v, owner, inputs):
    """Sum over the series of each input but the total rate, which is the one that asks [..., inputs]."""
    return np.stack([v[..., owner[1:] == j].sum(-1) for j in inputs], -1)


def main():
    d, z, p, parts = ip.data("D"), np.load(st.STORE / "structures.npz"), g.panel(), wd.load("D")
    rows, at, names = np.flatnonzero(p["keep"]), g.cells(p, un.sister()), d["names"]
    inputs, owner = wd.layout("D")[:2]
    inputs, js = list(inputs), range(1, len(inputs))
    marks = {r["case"]: r for r in json.loads((HERE / "observed.json").read_text())["rows"] if r["input"] == "total"}
    both = lambda i: [int(j) for j in z["trees"][i] if j in set(z["transformer"][i])]  # noqa: E731
    out = {"example": {}, "reports": {}, "share of attention against the size of the Shapley parts of the transformer": {}}

    third = np.flatnonzero((d["end"] % 4 == 2) & np.isfinite(z["carried"][0]).all(1))
    share, year_of = by_input(shares(z["carried"]), owner, js), (d["end"] + 1) // 4  # year of the models that issue the origin
    for c in ("DEU", "CYP"):
        i = next(k for k in third if d["end"][k] == 4 * 2024 + 2 and names[d["country"][k]] == c)
        usual = share[:, (year_of == year_of[i]) & np.isfinite(share[0, :, 0])].mean(1)
        out["example"][c] = {"rate": float(d["x"][i, -1, 0]), "last year": float(d["x"][i, -1, 0] - d["x"][i, -5, 0]), "precedents": [{"economy": names[d["country"][j]], "origin": quarter(d["end"][j]), "by": [k for k in ("trees", "transformer") if j in z[k][i]], "rate": float(d["x"][j, -1, 0]), "last year": float(d["x"][j, -1, 0] - d["x"][j, -5, 0]), "then": d["y"][j].tolist()} for j in dict.fromkeys([*z["trees"][i], *z["transformer"][i]])],
                             "outcome": d["y"][i].tolist(), "forecast": ((z["f trees"][i] + z["f transformer"][i]) / 2).tolist(),
                             "share": {inputs[j]: {"seeds": share[:, i, k].tolist(), "usual": float(usual[:, k].mean()), "less the usual one": (share[:, i, k] - usual[:, k]).tolist()} for k, j in enumerate(js)}}

    idx = parts["idx"][np.isin(parts["idx"], third)]
    co, year = d["country"][idx], d["end"][idx] // 4
    size = np.abs(parts["timexer"]["stored"][np.isin(parts["idx"], third)]).sum(2).mean(2)[:, 1:]
    size = st.seasonless(shares(size), year)
    for kind in ("cross", "carried"):
        v = st.ranked(st.seasonless(by_input(shares(z[kind][:, idx]).mean(0), owner, js), year), size)
        out["share of attention against the size of the Shapley parts of the transformer"][kind] = {n: g.boot(lambda w, m=m: (w @ v[m]) / w.sum(), co[m], year[m]) | {"cases": int(m.sum())} for n, m in (("2014-2022", year < LATE), ("2023-2025", year >= LATE))}

    for name in ("choice", "held out"):
        r = [i for i in rows[at[name].any(1)] if d["end"][i] % 4 == 2]
        t = {"cases": len(r), "confirmed": 0, "with a report": 0, "movement of the total in a sentence": 0, "also in a table or an estimate": 0, "cases with one in a sentence": 0, "cases with one, wider rule": 0}
        for i in r:
            got = [marks.get(f"{names[d['country'][j]]}-{d['end'][j] // 4}") for j in both(i) if d["end"][j] % 4 == 2]
            got = [m for m in got if m]
            strict, wide = ([m for m in got if m["class"] == "documented"], [m for m in got if m["status"] == "documented"])
            for k, v in zip(list(t)[1:], (len(both(i)), len(got), len(strict), len(wide), bool(strict), bool(wide))):
                t[k] += v
        out["reports"][name] = t
    (HERE / "precedents.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    o = main()
    print(o["reports"])
    print({k: {n: [round(v["value"], 2), *np.round(v["both"], 2).tolist(), v["cases"]] for n, v in t.items()} for k, t in o["share of attention against the size of the Shapley parts of the transformer"].items()})
    for c, e in o["example"].items():
        print(c, np.round(e["forecast"], 2), len(e["precedents"]))
        for k, v in e["share"].items():
            print("  ", f"{k:14s}", np.round(v["usual"], 3), np.round(v["less the usual one"], 3), np.round(np.mean(v["less the usual one"]), 3))
