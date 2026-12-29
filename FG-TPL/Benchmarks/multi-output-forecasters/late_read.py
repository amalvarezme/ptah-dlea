"""The reasons of PTAH with GDP one quarter late (arm Q of inputs.py) beside those with GDP on time (arm D).  Rule in the task log (L321), fixed before running.

PYTHONPATH=../../../src python late_read.py     reads the stored parts of both arms (`wide.py whole Q`) and writes late.json

The definitions are those of full.py and wide.py.  Prices stay on time and every series is the revised one, so this measures the delay and not the revision."""
import json
from pathlib import Path

import asked as ak
import full as fu
import hybrid as hy
import inputs as ip
import numpy as np
import quarters as qu
import wide as wd

HERE, GDP, H4, LAST = Path(__file__).resolve().parent, fu.NAMES.index("output"), fu.H4, fu.LAST
REST = [j for j in range(len(fu.NAMES)) if j != GDP]


def kept(a, b):
    """Horizons where a firm relation of GDP in `a` is firm in `b` with the same sign, by piece [pieces, inputs, horizons]."""
    row = lambda on, k: [int(h) + 1 for h in np.flatnonzero(on[k])]  # noqa: E731
    x, y = a[:, GDP], b[:, GDP]
    return {p: {"on time": row(x != 0, k), "late": row(y != 0, k), "kept": row((x != 0) & (x == y), k)} for k, p in enumerate(fu.P)}


def share(on, real):
    """Weighted share of `on` among the reasons `real` [cases, inputs], as a function of the weights of the cases."""
    return lambda w: (w[:, None] * (on & real)).sum() / (w[:, None] * real).sum()


def same_sign(a, b, co, year):
    """Share of the reasons with one sign in both arms [cases, inputs]: GDP, the inputs whose data did not change, and the difference."""
    real, equal = (a != 0) & (b != 0), np.sign(a) == np.sign(b)
    gdp, rest = share(equal[:, [GDP]], real[:, [GDP]]), share(equal[:, REST], real[:, REST])
    return {"GDP": hy.interval(gdp, co, year), "other inputs": hy.interval(rest, co, year), "difference": hy.interval(lambda w: gdp(w) - rest(w), co, year)}


def documented(rows, word):
    """Whether the sentences of the report state the movement `word` that the forecaster reads, by case."""
    return np.array([r["class"] in ("documented", "states another movement") and r["stated"] == w for r, w in zip(rows, word)])


def main():
    d = {a: ip.data(a) for a in "DQ"}
    third = {a: wd.load(a) for a in "DQ"}
    every = {a: wd.load(a, ("third", "others"), qu.YEARS) for a in "DQ"}
    idx = third["D"]["idx"]
    assert np.array_equal(idx, third["Q"]["idx"])
    co, year = d["D"]["country"][idx], d["D"]["end"][idx] // 4
    stored = np.load(ip.FORECASTS / "Q.npz")
    gap = {m: float(np.nanmax(np.abs(third["Q"][m]["forecast"] - stored[m][idx]))) for m in ("trees", "timexer")}
    out = {"cases": len(idx), "largest distance to the stored forecast": gap}

    from joblib import Parallel, delayed
    jobs = [(a, n) for a in "DQ" for n in fu.READINGS]
    res = {a: {} for a in "DQ"}
    for (a, n), t in zip(jobs, Parallel(14)(delayed(fu.relations)(third[a], every[a], n, d[a]) for a, n in jobs)):
        res[a][n] = t
    firm = {a: fu.firm(r) for a, r in res.items()}
    count = lambda m: {p: int((m[i] != 0).sum()) for i, p in enumerate(fu.P)}  # noqa: E731
    out["relations of GDP"] = kept(firm["D"], firm["Q"]) | {"slopes": {a: {p: res[a]["stored"]["relations"][p]["output"] for p in fu.P} for a in "DQ"},
                                                            "clear in each reading": {a: {n: {p: [int(s) for s in fu.clear(t)[k, GDP]] for k, p in enumerate(fu.P)} for n, t in res[a].items()} for a in "DQ"}}
    out["all relations"] = {"firm on time": count(firm["D"]), "firm late": count(firm["Q"]), "firm in both, same sign": count(np.where(firm["D"] == firm["Q"], firm["D"], 0)),
                            "opposite signs": count(firm["D"] * firm["Q"] < 0), "names on time": fu.named(firm["D"] != 0), "names late": fu.named(firm["Q"] != 0)}

    v, sure, stable = ({a: wd.marks(p)[k] for a, p in third.items()} for k in range(3))
    out["same sign on time and late"] = {p: {f"quarter {h + 1}": same_sign(v["D"][:, :, k, h], v["Q"][:, :, k, h], co, year) for h in range(4)} for k, p in enumerate(fu.P)}
    last = {a: v[a][:, :, LAST, H4] for a in "DQ"}
    weight = {a: np.abs(q) / np.abs(q).sum(1, keepdims=True) for a, q in last.items()}
    of = lambda q, a: float(q[a][:, GDP, LAST, H4][last[a][:, GDP] != 0].mean())  # noqa: E731
    out["last-year reasons of GDP, four quarters"] = {a: {"reasons": int((last[a][:, GDP] != 0).sum()), "confirmed": of(sure, a), "stable": of(stable, a), "weight in the last-year parts": float(weight[a][:, GDP].mean()),
                                                          "mean size": float(np.abs(last[a][:, GDP]).mean()), "largest of its case": float((np.abs(last[a]).argmax(1) == GDP).mean())} for a in "DQ"}
    out["last-year reasons of GDP, four quarters"]["late less on time"] = {
        "confirmed": hy.interval(lambda w: share(sure["Q"][:, [GDP], LAST, H4], last["Q"][:, [GDP]] != 0)(w) - share(sure["D"][:, [GDP], LAST, H4], last["D"][:, [GDP]] != 0)(w), co, year),
        "weight": hy.interval(lambda w: (w @ (weight["Q"] - weight["D"])[:, GDP]) / w.sum(), co, year)}

    rows = [r for r in json.loads((HERE / "asked_growth.json").read_text())["rows"] if r["input"] == "output"]
    names = d["D"]["names"]
    assert [r["case"] for r in rows] == [f"{names[c]}-{y}" for c, y in zip(co, year)]
    word = {a: [ak.moved(x, "output") for x in fu.moves(d[a], idx)[1][:, GDP]] for a in "DQ"}
    said = {a: documented(rows, w) for a, w in word.items()}
    assert np.array_equal(said["D"], [r["class"] == "documented" for r in rows])
    out["documented reasons of GDP"] = {"on time": int(said["D"].sum()), "late": int(said["Q"].sum()), "in both": int((said["D"] & said["Q"]).sum()), "movement read alike": float(np.mean([a == b for a, b in zip(word["D"], word["Q"])])),
                                        "confirmed and documented": {a: int((said[a] & sure[a][:, GDP, LAST, H4]).sum()) for a in "DQ"},
                                        "same sign of the reason among those documented on time": float((np.sign(last["D"]) == np.sign(last["Q"]))[said["D"], GDP].mean())}
    (HERE / "late.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: q for k, q in out.items() if k != "relations of GDP"}, indent=1), json.dumps({k: q for k, q in out["relations of GDP"].items() if k in fu.P}))


if __name__ == "__main__":
    main()
