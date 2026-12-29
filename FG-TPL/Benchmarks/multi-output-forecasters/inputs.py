"""Do the ten series that PSANH reads and this forecaster does not make it more accurate?  Rule in the task log (L129), fixed before running.

inputs.py run ARM [ARM...]  forecasts of trees, transformer and ridge: A the eight series, B with four more of ILOSTAT, C with six Eurostat flows, D with the ten,
                            E1 E2 with the ten of another economy
P adds to C and B the growth of GDP and of consumer prices (L286), and W is P without them, the forecaster of the first version.
X S V N Z are P with expected growth, economic sentiment, the vacancy rate, three institutions, and all of them (L326, outlook.py).  Since L346 D, the main
model, is Z: 26 series.  Q is D with GDP one quarter late (L316).
inputs.py read              writes inputs.json
The flows come from `sister-panel.csv` in the cache, the panel that the sister repository builds (read only)."""
import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import common as cm
import gdp
import hybrid as hy
import nets
import numpy as np
import outlook as ol
import pandas as pd
import score as sc
import tables
import torch
from joblib import Parallel, delayed

HERE, STORE, JOBS = Path(__file__).resolve().parent, cm.CACHE / "multi-output-inputs", int(os.environ.get("JOBS", 18))
FORECASTS = cm.CACHE / os.environ.get("FORECASTS", "multi-output-inputs-equal")  # multi-output-inputs: the net trained with the total rate never hidden
RATES, FLOWS = ("une25", "share_adv", "share_int", "share_bas"), ("p_EU", "p_EI", "p_UE", "p_UI", "p_IE", "p_IU")
MACRO = ("gdp", "cpi")  # four-quarter growth, from panel_macro.py; before the flows, which must stay last (wide.split)
FURTHER = ol.EXPECTED + ol.SENTIMENT + ol.VACANCY + ol.INSTITUTIONS  # L346: the main model reads them too
FULL = RATES + MACRO + FURTHER + FLOWS
ARMS = {"A": (), "B": RATES, "C": FLOWS, "W": RATES + FLOWS, "P": RATES + MACRO + FLOWS, "D": FULL, "E1": FULL, "E2": FULL, "Q": FULL}
WIDER = {k: RATES + MACRO + v + FLOWS for k, v in {"X": ol.EXPECTED, "S": ol.SENTIMENT, "V": ol.VACANCY, "N": ol.INSTITUTIONS, "Z": FURTHER, "G": ol.EXPECTED + ("union", "self_employed")}.items()}
YEARS, MEMBERS = [*cm.DEV, *cm.TEST], ("trees", "timexer", "ridge")
PERIODS = {"2012-2021": cm.DEV, "2022-2025": cm.TEST, "2012-2019": range(2012, 2020), "2020-2021": (2020, 2021)}


def series():
    """{(economy, quarter): the ten series}; flows in percent, like the rest."""
    a = pd.read_csv(cm.CACHE / "ilostat/panel.csv").set_index(["country", "quarter"])
    macro = a[list(MACRO)]
    b = 100 * pd.read_csv(STORE / "sister-panel.csv").set_index(["country", "quarter"])[list(FLOWS)]
    a = a[a.une15.notna() | a.part15.notna() | a.emp15.notna() | a[list(RATES)].notna().any(axis=1)][list(RATES)].join(b)  # the rows of the first version
    return a.join(macro, how="outer")


def add(d, s, names, take=None):
    """The samples with the series `names` as last channels; `take` gives each economy those of another."""
    take, empty = take or {}, np.full(len(names), np.nan)
    at = {k: v for k, v in zip(s.index, s[list(names)].to_numpy(float))}
    z = np.array([[at.get((take.get(n, n), e - cm.L + 1 + t), empty) for t in range(cm.L)] for n, e in ((str(d["names"][c]), int(e)) for c, e in zip(d["country"], d["end"]))])
    return d | {"x": np.concatenate([d["x"], z], 2)}


def late(s, name="gdp"):
    """The series `name` as known one quarter later: each quarter takes the value of the one before."""
    return s.assign(**{name: [s[name].get((c, q - 1), np.nan) for c, q in s.index]})


def data(arm):
    if arm[0] in WIDER and arm[1:]:  # a control of L330: the new series are those of another economy, the rest is its own
        d, new = data("P"), [n for n in WIDER[arm[0]] if n not in ARMS["P"]]
        at, other = d["x"].shape[2] - len(FLOWS), gdp.swap([str(n) for n in d["names"]], int(arm[1:]))
        z = add(d, ol.series(), new, other)["x"]
        return d | {"x": np.concatenate([z[..., :at], z[..., at + len(FLOWS):], z[..., at:at + len(FLOWS)]], 2)}
    d, names = cm.load(), (ARMS | WIDER)[arm]
    if not names:
        return d
    s = series().join(ol.series(), how="outer") if set(FURTHER) & set(names) else series()
    return add(d, late(s) if arm == "Q" else s, names, gdp.swap([str(n) for n in d["names"]], int(arm[1:])) if arm[0] == "E" else None)


def job(arm, kind, year, seed=0):
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    d = data(arm)
    p = cm.fold(d, year)
    idx, lam = p["test"][0], None
    if kind == "timexer":
        return arm, kind, seed, idx, gdp.apply(gdp.net(d, year, seed), gdp.take(d, idx))
    if kind == "ridge":
        va, yv = p["valid"]
        lam = min(tables.PENALTIES, key=lambda q: np.nanmean(np.abs(tables.fit_predict(kind, True, d, p["inner"], va, q) - yv[va])))
    return arm, kind, 0, idx, tables.fit_predict(kind, True, d, p["train"], idx, lam)


def run(arms):
    FORECASTS.mkdir(exist_ok=True)
    n = len(cm.load()["y"])
    jobs = [(a, "timexer", y, s) for y in YEARS[::-1] for a in arms for s in nets.SEEDS] + [(a, k, y) for y in YEARS for a in arms for k in ("trees", "ridge")]
    out = {(a, k): np.full((3 if k == "timexer" else 1, n, cm.H), np.nan) for a in arms for k in MEMBERS}
    for arm, kind, seed, idx, p in Parallel(JOBS)(delayed(job)(*j) for j in jobs):
        out[arm, kind][seed, idx] = p
    for a in arms:
        np.savez(FORECASTS / f"{a}.npz", **{k: out[a, k].mean(0) for k in MEMBERS})


def verdict(gain):
    """Which arms pass the rule; `gain` = {arm: {period: {"value", "both"}}} of the path error less that of A."""
    old, new = "2012-2021", "2022-2025"
    return {a: bool(gain[a][old]["both"][1] < 0 and gain[a][new]["value"] <= .005 and all(gain[a][old]["value"] < gain[e][old]["value"] for e in ("E1", "E2"))) for a in ("B", "C", "D")}


def late_held_out():
    """Held-out errors of D and Q with the cut of the accuracy table, where a fourth-quarter origin takes the model of the year after, and Q less D; and those of D and W when it takes the model of its own year."""
    import wide as wd

    d, f = cm.load(), {}
    due = d["end"][:, None] + np.arange(1, cm.H + 1)
    asked = (due // 4 >= 2023) & (due // 4 <= 2025)
    for a in "DQ":
        p, z = np.load(FORECASTS / f"{a}.npz"), np.load(wd.STORE / f"{a}-last-quarter.npz")
        v = (p["trees"] + p["timexer"]) / 2
        v[z["idx"]] = (z["trees"] + z["timexer"]) / 2
        f[a] = np.where(asked, np.abs(v - d["y"]), np.nan)
    out = {}
    for name, cut in (("one quarter", lambda e: e[:, 0]), ("path", lambda e: e.mean(1))):
        e = {a: cut(v) for a, v in f.items()}
        ok = np.isfinite(e["D"]) & np.isfinite(e["Q"])
        z = (e["Q"] - e["D"])[ok]
        out[name] = {"cells": int(ok.sum()), "D": float(e["D"][ok].mean()), "Q": float(e["Q"][ok].mean()), "Q less D": hy.interval(lambda w, z=z: (w @ z) / w.sum(), d["country"][ok], d["end"][ok] // 4)}
        own = {a: np.load(FORECASTS / f"{a}.npz") for a in "DW"}
        out[name]["model of the year of the origin"] = {a: float(cut(np.where(asked, np.abs((p["trees"] + p["timexer"]) / 2 - d["y"]), np.nan))[ok].mean()) for a, p in own.items()}
    return out


def read():
    d, s, f = cm.load(), series(), {a: np.load(FORECASTS / f"{a}.npz") for a in ARMS}
    f = {a: {k: v[k] for k in MEMBERS} | {"mean": (v["trees"] + v["timexer"]) / 2} for a, v in f.items()}
    stored, year = sc.predictions(cm.CACHE / "multi-output"), d["end"] // 4
    m = np.isin(year, YEARS)
    with_flows = np.isin(d["country"], [k for k, n in enumerate(d["names"]) if s.loc[str(n), "p_EU"].notna().sum() >= cm.L])
    out = {"largest distance of arm A to the stored forecasts": {k: float(np.nanmax(np.abs(f["A"][k] - stored[f"{k}/x"])[m])) for k in ("trees", "ridge")}, "economies with flows": [str(d["names"][k]) for k in np.unique(d["country"][with_flows])],
           "share of windows with flows at the origin": {k: float(np.isfinite(data("C")["x"][np.isin(year, [*ys]), -1, -1]).mean()) for k, ys in PERIODS.items()}}
    miss = {a: {k: np.abs(v - d["y"]) for k, v in q.items()} for a, q in f.items()}

    def less(arm, kind, ys, h, only=True, base="A"):
        z = miss[arm][kind] - miss[base][kind]
        z = z.mean(1) if h is None else z[:, h]
        ok = np.isin(year, [*ys]) & np.isfinite(z) & only
        i = hy.interval(lambda w: (w @ z[ok]) / w.sum(), d["country"][ok], year[ok])
        return {f"error of {base}": float((miss[base][kind].mean(1) if h is None else miss[base][kind][:, h])[ok].mean()), "origins": int(ok.sum())} | i

    for name, h in (("path", None), ("one quarter", 0), ("four quarters", 3)):
        out[name] = {k: {a: {p: less(a, k, ys, h) for p, ys in PERIODS.items()} for a in list(ARMS)[1:]} for k in ("mean", *MEMBERS)}
    out["path, economies with flows"] = {a: {p: less(a, "mean", ys, None, with_flows) for p, ys in PERIODS.items()} for a in ("C", "D")}
    out["GDP and prices: D less W"] = {name: {k: {p: less("D", k, ys, h, base="W") for p, ys in PERIODS.items()} for k in ("mean", *MEMBERS)} for name, h in (("path", None), *((f"quarter {h + 1}", h) for h in range(cm.H)))}
    out["the last series added"] = {f"{x} less {b}": {name: {p: less(x, "mean", ys, h, base=b) for p, ys in (PERIODS | {"2023-2025": range(2023, 2026)}).items()} for name, h in (("path", None), ("one quarter", 0))} for x, b in (("P", "W"), ("D", "P"))}  # P: 20 series, W: 18
    out["GDP one quarter late"] = {f"Q less {b}": {name: {k: {p: less("Q", k, ys, h, base=b) for p, ys in (PERIODS | {"2023-2025": range(2023, 2026)}).items()} for k in ("mean", *MEMBERS)} for name, h in (("path", None), *((f"quarter {h + 1}", h) for h in range(cm.H)))} for b in "DW"} | {"held out, cut of the accuracy table": late_held_out()}
    out["adopted by the rule"] = verdict(out["path"]["mean"])
    (HERE / "inputs.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    run(sys.argv[2:]) if sys.argv[1] == "run" else read()
