"""The forecaster of the text with all 26 series: every reading of the text again, and its relations beside those of PSANH, SARIMA, LSTNet and ridge.
Rules in the task log (L144, L147, L148).

PYTHONPATH=../../../src python full.py     reads stored parts only; writes full.json and full_psanh.json

The definitions are those of quarters_read.py, triad.py and robust_read.py; what changes is that there are nineteen inputs, that an economy without
flows has no reasons from them, and that the reports were read three times: for six inputs (observed.py), for another five and for GDP growth and
inflation (asked.py).  The documented shares are over the thirteen, with those of the eleven labor inputs beside them."""
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import adopted as ad
import common as cm
import hybrid as hy
import inputs as ip
import numpy as np
import pieces_read as pr
import psanh as ps
import quarters as qu
import quarters_read as qr
import robust as rb
import others as ot
import robust_read as rr
import triad as tr
import wide as wd

HERE, H4, LAST, P = Path(__file__).resolve().parent, 3, 1, ("level", "last year")
DRAWS = ("draw0", *rb.DRAWS)
READINGS = ("stored", *DRAWS, "near", "own", "quarters")
NAMES, OWNER, UNIONS, GROUPS = wd.layout("D")
FIRST = [int(np.flatnonzero(OWNER == j)[0]) for j in range(len(NAMES))]
READ = np.array([n not in wd.UNREAD for n in NAMES])  # the inputs that reports were read for
NOT_READ = [n for n in NAMES if n in wd.UNREAD]
SIX = len(cm.GROUPS)  # those of observed.py, first in the layout
LABOR = np.array([n not in ("output", "prices", *wd.FURTHER.values()) for n in NAMES])  # the eleven inputs of the first version


def moves(d, idx):
    """Level and last-year change of the first series of each input."""
    x = d["x"][idx][:, :, FIRST]
    return x[:, -1], x[:, -1] - x[:, -5]


def members(p):
    """The forecasters to compare: the two of the text, or another one as a whole."""
    return {"whole": p["mean"]} if "mean" in p else {m: p[m] for m in ("trees", "timexer")}


def reading(third, every, name, d):
    """Origins, moves [pieces][cases, inputs] and {member: parts, forecast}; `quarters` joins those at hand and takes the season away."""
    p = every if name == "quarters" else third
    fill = "stored" if name == "quarters" else name
    ok = ~np.isnan(next(iter(members(p).values()))[fill]).any((1, 2, 3))
    idx, t = p["idx"][ok], {m: {"owen": q[fill][ok], "forecast": q["forecast"][ok]} for m, q in members(p).items()}
    z = list(moves(d, idx))
    if name == "quarters":
        a, q = d["country"][idx], d["end"][idx] % 4
        z, t = [rr.seasonless(u, a, q) for u in z], {m: {k: rr.seasonless(v, a, q) for k, v in r.items()} for m, r in t.items()}
    if name == "own":
        for i, (e, c) in enumerate(zip(d["end"][idx], d["country"][idx])):
            known = rb.past(d, e // 4, 2)
            for k, u in enumerate(moves(d, known[d["country"][known] == c])):
                z[k][i] -= np.nanmean(u, 0)
    return idx, z, t


def relations(third, every, name, d):
    idx, z, t = reading(third, every, name, d)
    co, year = d["country"][idx], d["end"][idx] // 4
    out = {"cases": len(idx), "relations": {p: {v: {m: rr.slopes(z[k][:, j], q["owen"][:, j, k], co, year) for m, q in t.items()} for j, v in enumerate(NAMES)} for k, p in enumerate(P)}}
    if name in ("stored", "quarters"):
        out["level and last-year change together"] = {m: rr.joint(z[0][:, 0], z[1][:, 0], q["forecast"], co, year) for m, q in t.items()}
    return out


def clear(t):
    """Sign of each relation where every member has it with an interval that leaves zero out, else 0 [pieces, inputs, horizons]."""
    side = lambda q: np.array([np.sign(lo) if lo * hi > 0 else 0 for lo, hi in q["both"]])  # noqa: E731
    s = np.array([[[side(q) for q in t["relations"][p][v].values()] for v in NAMES] for p in P])
    return np.where((s == s[:, :, :1]).all(2), s[:, :, 0], 0)


def firm(res):
    """Sign of the relations clear in the sample of the text and kept by the other past origins, the near replacement and the quarters; else 0."""
    s = {k: clear(t) for k, t in res.items()}
    return s["stored"] * np.all([s[k] == s["stored"] for k in (*DRAWS, "near", "quarters")], 0)


def named(m):
    return {p: {v: [h + 1 for h in range(cm.H) if m[i, j, h]] for j, v in enumerate(NAMES) if m[i, j].any()} for i, p in enumerate(P)}


def compared(res):
    """Which firm relations the other forecasters hold."""
    a = firm(res["this forecaster"])
    count = lambda m: {p: int((m[i] != 0).sum()) for i, p in enumerate(P)}  # noqa: E731
    out = {"possible": int(a.size), "firm": count(a), "names": named(a != 0)}
    others = {k: firm(v) for k, v in res.items() if k != "this forecaster"}
    for k, b in others.items():
        out[k] = {"firm": count(b), "names": named(b != 0), "also firm here, same sign": count((a == b) & (a != 0)), "their names": named((a == b) & (a != 0)), "opposite signs": count(a * b < 0)}
    reads = lambda k: np.array([[k != "SARIMA" or v in ad.READS for v in NAMES]] * len(P))[..., None]  # noqa: E731
    every = (a != 0) & np.all([(b == a) | ~reads(k) for k, b in others.items()], 0)
    return out | {"firm in every forecaster that reads the input": count(every), "their names in every forecaster": named(every)}


def alike(parts, h):
    """Rank correlation of the parts by group between every pair of forecasters, mean over the groups that both read; the same cases for all."""
    one, out = np.ones(len(next(iter(parts.values())))), {}
    who = list(parts)
    for i, a in enumerate(who):
        for b in who[i + 1:]:
            on = [g for g in range(len(GROUPS)) if np.ptp(parts[a][:, g, h]) > 0 and np.ptp(parts[b][:, g, h]) > 0]
            out[f"{a} / {b}"] = float(np.mean([wd.alike(one, parts[a][:, g, h], parts[b][:, g, h]) for g in on]))
    return out


def consensus(value, others, said, co, year):
    """Documented share of the last-year reasons where every other forecaster that reads the input gives the same sign, less the share where one does not [cases, inputs]."""
    real = value != 0
    every = np.all([(np.sign(b) == np.sign(value)) | (b == 0) for b in others.values()], 0)
    share = lambda w, on: (w[:, None] * on * said).sum() / (w[:, None] * on).sum()  # noqa: E731
    return {"reasons": int(real.sum()), "all agree": float(every[real].mean()), "documented, all agree": float(said[every & real].mean()), "documented, some do not": float(said[~every & real].mean()),
            "difference": hy.interval(lambda w: share(w, every & real) - share(w, ~every & real), co, year),
            "inside each input": hy.matched(every[..., None], said[..., None], np.broadcast_to(np.arange(value.shape[1])[None, :, None], (*value.shape, 1)), real[..., None], co, year)["difference_at_equal_size"],
            "equal sign with each": {k: float((np.sign(b) == np.sign(value))[real & (b != 0)].mean()) for k, b in others.items()}}


def trust(q, co, year):
    """Of another forecaster, last year and four quarters: share of its reasons whose sign every other filling keeps, and share of the weight whose sign the path gives too."""
    v = q["stored"][:, :, LAST, H4]
    real, sign = v != 0, np.sign(v)
    kept = np.all([np.isnan(o[:, :, LAST, H4]) | (np.sign(o[:, :, LAST, H4]) == sign) for o in wd.others(q)], 0)
    both, weight = np.sign(q["path"][:, :, LAST, H4]) == sign, np.abs(v) / np.abs(v).sum(1, keepdims=True)
    return {"stable, share of the reasons": hy.interval(lambda w: (w[:, None] * kept * real).sum() / (w[:, None] * real).sum(), co, year), "both methods, share of the weight": hy.interval(lambda w: w @ (weight * both).sum(1) / w.sum(), co, year)}


def block(parts):
    """Sum of the parts of the tied inputs for each case, four quarters ahead."""
    return parts[..., H4][:, np.isin(NAMES, ad.READS)].sum((1, 2))


def offset(parts):
    """Four quarters ahead: size of all parts against the net change, and the same with total, participation and employment as one block.
    The three are tied by an identity (unemployment = 1 - employment / participation), so a model that weighs them freely gives parts that cancel (L152)."""
    v = parts[..., H4]
    tied = np.isin(NAMES, ad.READS)
    joined = np.concatenate([v[:, tied].sum(1, keepdims=True), v[:, ~tied]], 1)
    return {"size": float(np.abs(v).sum((1, 2)).mean()), "net": float(np.abs(v.sum((1, 2))).mean()), "size with the tied inputs joined": float(np.abs(joined).sum((1, 2)).mean())}


def by_input(said):
    """Documented reasons of each input [cases, inputs]; an input that no report was read for is not a zero."""
    return {n: int(said[:, j].sum()) if READ[j] else "not read" for j, n in enumerate(NAMES)}


def grades(value, sure, said, stable):
    """Evidence of each last-year reason [cases, inputs]: count, share of the weight of a case and share of stable reasons."""
    weight, real = np.abs(value) / np.abs(value).sum(1, keepdims=True), value != 0
    sets = {"confirmed and documented": sure & said, "confirmed only": sure & ~said, "documented only": ~sure & said, "open": ~sure & ~said}
    return {k: {"reasons": int((m & real).sum()), "weight": float((weight * m).sum(1).mean()), "stable": float(stable[m & real].mean())} for k, m in sets.items()}


def when(d):
    """The last-year part placed in its four quarters by the path or in equal shares, against the exact quarters of 54 cases."""
    out, stored = {}, wd.load("D")
    for m, names in (("trees", ("trees",)), ("timexer", ("net0", "net1", "net2"))):
        z = [[np.load(wd.STORE / f"D-{y}-{n}-dates.npz") for y in qu.YEARS] for n in names]
        join = lambda k: np.mean([np.concatenate([a[k] for a in q]) for q in z], 0)  # noqa: E731, B023
        idx = np.concatenate([a["idx"] for a in z[0]])
        total = ad.pick({"idx": stored["idx"], "p": stored[m]["draw0"]}, idx)["p"][:, :, LAST]
        reads = {"path": pr.placed(total, join("path")[:, :, 2:]), "equal split": np.repeat(total[:, :, None] / 4, 4, 2)}
        out[m] = {"cases": len(idx)} | qr.compare(join("stored")[:, :, 2:], reads, [("path", "equal split")], d["country"][idx], d["end"][idx] // 4)
    return out


def levels():
    """As `psanh.ours`, for the forecaster with all the series."""
    d, f, z = cm.load(), np.load(ip.FORECASTS / "D.npz"), np.load(wd.STORE / "D-last-quarter.npz")
    stored = (f["trees"] + f["timexer"]) / 2
    same, last = stored.copy(), d["x"][:, -1, :1]
    same[z["idx"]] = (z["trees"] + z["timexer"]) / 2
    keys = [f"{d['names'][c]}|{e}" for c, e in zip(d["country"], d["end"])]
    return tuple(dict(zip(keys, v + last)) for v in (same, stored, d["y"]))


def main():
    from joblib import Parallel, delayed

    d, p = ip.data("D"), wd.load("D")
    idx = p["idx"]
    co, year = d["country"][idx], d["end"][idx] // 4
    value, sure, stable = wd.marks(p)
    real, size = value != 0, np.abs(value)
    two = (np.sign(p["trees"]["stored"]) == np.sign(p["timexer"]["stored"])) & real
    out = {"cases": len(idx), "inputs": NAMES, "largest residual of the sum": float(np.abs(value.sum((1, 2)) + (p["trees"]["base"] + p["timexer"]["base"] - p["trees"]["forecast"] - p["timexer"]["forecast"]) / 2).max())}
    level, year_part = value[:, :, 0, H4], value[:, :, LAST, H4]
    out["level against last year"] = {n: {"opposite signs": float((np.sign(level[:, j]) != np.sign(year_part[:, j]))[real[:, j, 0, H4]].mean()), "cancelled": float(1 - np.abs(value[:, j, :, H4].sum(1)).sum() / size[:, j, :, H4].sum())} for j, n in enumerate(NAMES)}
    for k, name in enumerate(P):
        on = real[:, :, k]
        out[name] = {"confirmed, four quarters": float(sure[:, :, k, H4][on[..., H4]].mean()), "stable, four quarters": float(stable[:, :, k, H4][on[..., H4]].mean()), "reasons, four quarters": int(on[..., H4].sum()),
                     "stability": tr.stability(value[:, :, k], sure[:, :, k], two[:, :, k], stable[:, :, k], co, year)}

    rows = json.loads((HERE / "observed.json").read_text())["rows"]
    assert [r["case"] for r in rows[::SIX]] == [f"{d['names'][c]}-{y}" for c, y in zip(co, year)]
    said = np.zeros(year_part.shape, bool)
    for part in wd.answers():
        n = len(part) // len(idx)
        assert [r["case"] for r in part[::n]] == [r["case"] for r in rows[::SIX]]
        said[:, [NAMES.index(r["input"]) for r in part[:n]]] = np.array([r["class"] == "documented" for r in part]).reshape(-1, n)
    out["documented by input"] = by_input(said)
    out["inputs not read"] = {"inputs": NOT_READ, "reasons, four quarters": int((year_part[:, ~READ] != 0).sum())}
    out["grades"] = grades(year_part[:, READ], sure[:, READ, LAST, H4], said[:, READ], stable[:, READ, LAST, H4])
    out["weight of the last year documented"] = float((size[:, READ, LAST, H4] * said[:, READ]).sum(1).__truediv__(size[:, READ, LAST, H4].sum(1)).mean())
    out["labor inputs only"] = {"grades": grades(year_part[:, LABOR], sure[:, LABOR, LAST, H4], said[:, LABOR], stable[:, LABOR, LAST, H4]), "cases with a documented reason": int(said[:, LABOR].any(1).sum()),
                                "weight of the last year documented": float(((size[:, LABOR, LAST, H4] * said[:, LABOR]).sum(1) / size[:, LABOR, LAST, H4].sum(1)).mean())}
    out["cases with a documented reason"] = int(said[:, READ].any(1).sum())
    out["reports"] = tr.reports(rows, year_part[:, :SIX], sure[:, :SIX, LAST, H4], moves(d, idx)[1][:, :SIX], co, year)
    out["dates"] = when(d)

    psanh, more, every = ad.load(), ot.load(), ot.load(("third", "others"))
    q = {"this forecaster": (p, wd.load("D", ("third", "others"), qu.YEARS)), "PSANH": (psanh, ad.load(("third", "others")))} | {k: (more[k], every[k]) for k in more}
    jobs = [(who, n) for who in q for n in READINGS]
    res = {who: {} for who in q}
    for (who, n), t in zip(jobs, Parallel(14)(delayed(relations)(*q[who], n, d) for who, n in jobs)):
        res[who][n] = t
    out["firm relations"] = compared(res)
    out["relations"] = res

    on = np.array(sorted(set(more["SARIMA"]["idx"]) & set(idx)))
    here = ad.pick({"idx": idx, "trees": p["trees"], "timexer": p["timexer"], "value": value, "said": said}, on)
    theirs = {k: ad.pick({"idx": v[0]["idx"], "mean": v[0]["mean"]}, on)["mean"] for k, v in q.items() if k != "this forecaster"}
    parts = {k: wd.groups(v, NAMES)[0] for k, v in ({"trees": here["trees"]["stored"], "transformer": here["timexer"]["stored"]} | {k: v["stored"] for k, v in theirs.items()}).items()}
    c, y = d["country"][on], d["end"][on] // 4
    out["parts by group, rank correlation"] = {"cases": len(on), "one quarter": alike(parts, 0), "four quarters": alike(parts, H4)}
    out["agreement of the forecasters and the reports"] = consensus(here["value"][:, :SIX, LAST, H4], {k: v["stored"][:, :SIX, LAST, H4] for k, v in theirs.items()}, here["said"][:, :SIX], c, y)
    out["explanations of the others"] = {k: trust(v, c, y) for k, v in theirs.items()}
    out["size of the parts and net change"] = {}
    for fill in ("stored", "own"):  # the same cases for all, those with a past of their own economy in the second
        v = {"this forecaster": (here["trees"][fill] + here["timexer"][fill]) / 2} | {k: q[fill] for k, q in theirs.items()}
        ok = ~np.any([np.isnan(a).any((1, 2, 3)) for a in v.values()], 0)
        both = {k: block(a[ok]) for k, a in v.items()}
        out["size of the parts and net change"][fill] = {"cases": int(ok.sum())} | {k: offset(a[ok]) for k, a in v.items()} | {"rank correlation of the block with this forecaster": {k: float(wd.alike(np.ones(ok.sum()), both["this forecaster"], b)) for k, b in both.items() if k != "this forecaster"}}
    (HERE / "full.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    ps.read(levels, "full_psanh.json")
    main()
