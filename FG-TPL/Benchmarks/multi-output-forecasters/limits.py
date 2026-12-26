"""How far each mark of the explanation can be taken.  Rule in the task log (L159) for the class of the model; the rest are descriptions asked by the review (L157).

PYTHONPATH=../../../src python limits.py     reads stored parts only; writes limits.json"""
import itertools
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import common as cm
import full as fu
import hybrid as hy
import inputs as ip
import numpy as np
import quarters as qu
import robust as rb
import robust_read as rr
import wide as wd

HERE, H4, LAST = Path(__file__).resolve().parent, 3, 1
DRAWS = ("draw0", *rb.DRAWS)


def side(member, k, h=H4):
    """The sign that both methods give in one member, 0 where they differ [cases, inputs]."""
    a, b = (np.sign(member[m][:, :, k, h]) for m in ("stored", "path"))
    return np.where(a == b, a, 0)


def by_chance(a, b, real, year, co):
    """Share of reasons confirmed, with the second member of the same economy and with that of every other economy of the same year in turn."""
    same, other = ((a == b) & (a != 0)).astype(float), np.zeros(a.shape)
    for i in range(len(a)):
        peers = np.flatnonzero((year == year[i]) & (co != co[i]))
        if len(peers):
            other[i] = ((b[peers] == a[i]) & (a[i] != 0)).mean(0)
    share = lambda w, z: (w[:, None] * real * z).sum() / (w[:, None] * real).sum()  # noqa: E731
    return {"same economy": hy.interval(lambda w: share(w, same), co, year), "another economy": hy.interval(lambda w: share(w, other), co, year), "difference": hy.interval(lambda w: share(w, same - other), co, year)}


def redrawn(draws, real):
    """Reasons, and share of the weight of a case, whose sign differs between two draws of 16 origins and between two halves of 32 [cases, inputs] each."""
    def differ(a, b):
        flip, size = (np.sign(a) != np.sign(b)) & real, np.abs(a + b)
        return float(flip.sum() / real.sum()), float(((size * flip).sum(1) / size.sum(1)).mean())
    pairs = [differ(a, b) for a, b in itertools.combinations(draws, 2)]
    halves = [differ(draws[0] + draws[k], sum(draws[j] for j in range(1, 4) if j != k)) for k in (1, 2, 3)]
    return {n: dict(zip(("reasons", "weight"), np.mean(q, 0).tolist())) for n, q in (("two draws of 16", pairs), ("two halves of 32", halves))}


def pairs(base, parts, good, year):
    """Pairs of economies of one origin: how often the bases differ by more than all the parts together, and how often each side has a confirmed and documented reason."""
    more, both, n = 0, 0, 0
    for y in np.unique(year):
        for i, j in itertools.combinations(np.flatnonzero(year == y), 2):
            n, more, both = n + 1, more + (abs(base[i] - base[j]) > abs(parts[i] - parts[j])), both + (good[i] and good[j])
    return {"pairs": n, "bases differ more than the parts": more / n, "a confirmed and documented reason on both sides": both / n}


def together(z, parts, co, year):
    """Signs [pieces, inputs, horizons] of the relations whose slope is clear in every member with intervals that hold for all of them at once (largest standardized deviation over the draws)."""
    def slopes(w):
        out = []
        for k, u in enumerate(z):
            v = w[:, None] * ~np.isnan(u)
            x = np.nan_to_num(u - np.nansum(v * np.nan_to_num(u), 0) / v.sum(0))
            sd = np.nanstd(u, 0)
            out.append([np.einsum("ij,ijh->jh", v * x, p[:, :, k]) / (v * x * x).sum(0)[:, None] * sd[:, None] for p in parts])
        return np.array(out)  # pieces, members, inputs, horizons
    rng, one = np.random.default_rng(0), slopes(np.ones(len(co)))
    draws = np.array([slopes(hy.weights(co, year, rng)[1]) for _ in range(hy.DRAWS)])
    sd = np.nanstd(draws, 0)
    bound = np.nanpercentile(np.nanmax(np.abs(draws - one) / sd, (1, 2, 3, 4)), 95)
    s = np.where(np.abs(one) > bound * sd, np.sign(one), 0)
    return np.where((s == s[:, :1]).all(1), s[:, 0], 0), float(bound)


def unhidden(d):
    """Slopes of the last-year part of the total in the transformer trained with no series hidden, first draw."""
    files = [[np.load(cm.CACHE / f"multi-output-unhidden/D-{y}-net{n}-third.npz") for y in qu.YEARS] for n in range(3)]
    idx, v = np.concatenate([z["idx"] for z in files[0]]), np.mean([np.concatenate([z["stored"] for z in q]) for q in files], 0)
    return rr.slopes(fu.moves(d, idx)[1][:, 0], v[:, 0, LAST], d["country"][idx], d["end"][idx] // 4)


def main():
    d, p = ip.data("D"), wd.load("D")
    idx, two = p["idx"], [p["trees"], p["timexer"]]
    co, year = d["country"][idx], d["end"][idx] // 4
    value, sure, _ = wd.marks(p)
    out = {"cases": len(idx)}
    for k, name in enumerate(fu.P):
        real = value[:, :, k, H4] != 0
        draws = [((two[0][n] + two[1][n]) / 2)[:, :, k, H4] for n in DRAWS]
        gone = np.isnan(((two[0]["own"] + two[1]["own"]) / 2)[:, :, k, H4])
        out[name] = {"confirmed": by_chance(side(two[0], k), side(two[1], k), real, year, co), "exact signs of the members equal": float((np.sign(two[0]["stored"]) == np.sign(two[1]["stored"]))[:, :, k, H4][real].mean()),
                     "another sample of past origins": redrawn(draws, real), "reasons without a past of their own economy": float(gone[real].mean())}
    gap = lambda q: float(np.abs(q["path"].sum((1, 2)) - (q["forecast"] - q["base"])).mean() / np.abs(q["forecast"] - q["base"]).mean())  # noqa: E731
    out["integrated gradients, residual over the size of the change"] = {"trees": gap(two[0]), "transformer": gap(two[1])}

    # one origin, two economies
    grades = json.loads((HERE / "observed.json").read_text())["rows"], json.loads((HERE / "asked.json").read_text())["rows"]
    said = np.zeros(value.shape[:2], bool)
    for rows in grades:
        n = len(rows) // len(idx)
        said[:, [fu.NAMES.index(r["input"]) for r in rows[:n]]] = np.array([r["class"] == "documented" for r in rows]).reshape(-1, n)
    out["pairs of economies"] = pairs(((two[0]["base"] + two[1]["base"]) / 2)[:, H4], value[..., H4].sum((1, 2)), (said & sure[:, :, LAST, H4]).any(1), year)

    # all the relations at once
    s, bound = together(fu.moves(d, idx), [m["stored"] for m in two], co, year)
    out["relations clear in both members, intervals for all at once"] = {"bound, standard errors": bound, "count": {n: int((s[k] != 0).sum()) for k, n in enumerate(fu.P)}, "names": fu.named(s != 0)}

    # class of the model, L159
    equal = json.loads((HERE / "full.json").read_text())["relations"]["this forecaster"]["stored"]["relations"]["last year"]["total"]
    clear = lambda q: np.array([np.sign(lo) if lo * hi > 0 else 0 for lo, hi in q["both"]])  # noqa: E731
    free = unhidden(d)
    apart = (clear(equal["trees"]) * clear(equal["timexer"]) < 0) & (clear(free) == clear(equal["timexer"]))
    out["last year of the total by member"] = {**equal, "transformer, no series hidden": free, "horizons with opposite clear signs that hiding does not change": (np.flatnonzero(apart) + 1).tolist()}

    # the ten series against those of another economy, first draw on both sides
    e = wd.load("E1")
    assert (e["idx"] == idx).all()
    new = [k for k, n in enumerate(fu.NAMES) if n in wd.NEW]
    share = lambda q, f: (lambda v: v[:, new].sum((1, 2)) / v.sum((1, 2)))(np.abs((q["trees"][f] + q["timexer"][f])[..., H4]))  # noqa: E731
    a, b = share(p, "draw0"), share(e, "stored")
    out["weight of the five new inputs"] = {"own": float(a.mean()), "of another economy": float(b.mean()), "difference": hy.interval(lambda w: w @ (a - b) / w.sum(), co, year)}
    out["flows"] = {"economies with flows": len(set(co[p["flows"]])), "share of the cases": float(p["flows"].mean())}
    (HERE / "limits.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
