"""Checks of the third review (L175): opposite signs of level and movement against chance, the mark with a least size in each member, and the evidence dated by December.

PYTHONPATH=../../../src python contrast_checks.py     writes contrast_checks.json"""
import json
from collections import Counter
from pathlib import Path

import full as fl
import hybrid as hy
import inputs as ip
import limits as lm
import numpy as np
import wide as wd

HERE, H4, LAST, FLOORS = Path(__file__).resolve().parent, 3, fl.LAST, (.005, .01, .02)


def opposed(level, move, co, year):
    """Share of cases whose level and last-year part have opposite signs, beside the level with the last-year part of the other economies of the year [cases, inputs]."""
    real = (level != 0) & (move != 0)
    own, other = (np.sign(level) != np.sign(move)).astype(float), np.zeros(level.shape)
    for i in range(len(level)):
        peers = (year == year[i]) & (co != co[i])
        n = real[peers].sum(0)
        other[i] = np.where(n > 0, ((np.sign(move[peers]) != np.sign(level[i])) & real[peers]).sum(0) / np.maximum(n, 1), .5)
    share = lambda z, on: lambda w: (w[:, None] * on * z).sum() / (w[:, None] * on).sum()  # noqa: E731
    one = lambda on: {k: hy.interval(share(z, on), co, year) for k, z in (("own", own), ("another economy", other), ("difference", own - other))}  # noqa: E731
    return {"all": one(real)} | {n: one(real & (np.arange(level.shape[1]) == j)) for j, n in enumerate(ip_names())}


def ip_names():
    return wd.layout("D")[0]


def floored(value, sure, stable, least, two, co, year):
    """The difference at equal size of Table 5 when a confirmed reason must also reach a size in both members."""
    cell, on, out = hy.tenth(np.abs(value)), np.zeros(value.shape, bool), {}
    on[..., H4] = value[..., H4] != 0
    for t in (0, *FLOORS):
        big = least >= t
        out[f"{t}"] = {"share of the confirmed that keep the mark": float((sure & big & on).sum() / (sure & on).sum()), "against all the others": hy.matched(sure & big, stable, cell, on, co, year),
                       "among reasons of that size in both": hy.matched(sure, stable, cell, on & big, co, year),
                       "and one exact sign in both": hy.matched(sure, stable, cell, on & big & two, co, year)}
    return out


def main():
    d, p = ip.data("D"), wd.load("D")
    names, idx = ip_names(), p["idx"]
    co, year = d["country"][idx], d["end"][idx] // 4
    value, sure, stable = wd.marks(p)
    each = np.abs(np.stack([p[m]["stored"] for m in ("trees", "timexer")]))
    one_sign = np.sign(p["trees"]["stored"])[:, :, LAST] == np.sign(p["timexer"]["stored"])[:, :, LAST]
    lost = lambda a: [float(1 - np.abs(a[:, j].sum(1)).sum() / np.abs(a[:, j]).sum()) for j in range(len(names))]  # noqa: E731
    v = value[..., H4]
    out = {"level against last year": opposed(value[:, :, 0, H4], value[:, :, LAST, H4], co, year),
           "confirmed reasons of the last year with a least size in both members": floored(value[:, :, LAST], sure[:, :, LAST], stable[:, :, LAST], each.min(0)[:, :, LAST], one_sign, co, year)}
    out["size cancelled inside an input"] = {k: dict(zip(names, lost(a))) for k, a in (("the three parts", v), ("level and all movement", np.stack([v[:, :, 0], v[:, :, 1:].sum(2)], 2)), ("level and last year", v[:, :, [0, LAST]]))}
    table = json.loads((HERE / "full.json").read_text())  # the same readings as in the paper before anything is added
    shown = {n: float(np.mean((np.sign(value[:, j, 0, H4]) != np.sign(value[:, j, LAST, H4]))[value[:, j, 0, H4] != 0])) for j, n in enumerate(names)}
    assert all(abs(shown[n] - v["opposite signs"]) < 1e-9 for n, v in table["level against last year"].items())
    assert out["confirmed reasons of the last year with a least size in both members"]["0"]["against all the others"] == table["last year"]["stability"]["four quarters"]["confirmed against other"]
    rows = [r for f in ("observed.json", "asked.json") for r in json.loads((HERE / f).read_text())["rows"]]
    at = {f"{d['names'][c]}-{y}": i for i, (c, y) in enumerate(zip(co, year))}
    any_date, december = np.zeros((len(idx), len(names)), bool), np.zeros((len(idx), len(names)), bool)
    seen = [r for r in rows if r["class"] == "documented"]
    for r in seen:
        i, j = at[r["case"]], names.index(r["input"])
        any_date[i, j], december[i, j] = True, r["issued"] <= f"{r['case'][-4:]}-12"
    base = ((p["trees"]["base"] + p["timexer"]["base"]) / 2)[:, H4]
    whole = value.sum((1, 2))[:, H4]
    out["pairs of one origin"] = {k: lm.pairs(base, whole, (m & sure[:, :, LAST, H4]).any(1), year) for k, m in (("report of any date", any_date), ("report issued by December", december))}
    quotes = Counter((r["case"], r["quote"]) for r in seen)
    out["documented reasons"] = {"all": len(seen), "by December": int(december.sum()), "stated as stable": sum(r["stated"] == "stable" for r in seen), "that share their sentence with another": sum(n for n in quotes.values() if n > 1)}
    m = (sure & (value != 0))[:, :, LAST, H4]
    out["confirmed with a member below 0.01"] = float((each.min(0)[:, :, LAST, H4][m] < .01).mean())
    out["main reason of 2024"] = {c: {k: float(p[k]["stored"][at[f"{c}-2024"], 0, LAST, H4]) for k in ("trees", "timexer")} for c in ("DEU", "CYP")}
    (HERE / "contrast_checks.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
