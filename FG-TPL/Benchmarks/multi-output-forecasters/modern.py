"""TabICLv2, Chronos-2 and TSMixer beside PTAH, with the inputs, origins and cut of every other forecaster of the text.
Rule in the task log (L258), fixed before running.

modern.py data             samples and series, in the cache for the environment that has the pre-trained models
modern.py tsmixer          main environment
modern.py tabicl|chronos|tabicl-limits|chronos-limits   environment with `tabicl` and `chronos-forecasting`; HF_HOME points to the weights
modern.py read             writes modern.json
modern.py beside           writes modern-beside.json: PTAH with its 26 series, the others with the labor series of the first version

Every forecaster is stored twice: "x" reads every series that PTAH reads, and "u" only the total rate.  DEVICE=cuda:0 runs the pre-trained ones on a GPU;
"u" does not depend on the other series, so it repeats the stored forecasts of the first version and checks the device."""
import json
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import common as cm
import numpy as np
import psanh as ps

HERE, STORE = Path(__file__).resolve().parent, cm.CACHE / "multi-output-modern"
DATA, YEARS, SEEDS, EPOCHS = STORE / "data.npz", range(2012, 2026), (0, 1, 2), 150
NAMES = {"TabICLv2": "tabicl", "Chronos-2": "chronos", "TSMixer": "tsmixer"}
LIMITS, LIMIT_YEARS = (.05, .5, .95), range(2014, 2026)
DEVICE = os.environ.get("DEVICE", "cpu")
KEYS = ("x", "brk", "y", "country", "region", "end", "names", "regions")


def served(d, year):
    """Origins of the model fitted before `year`, as in uncertainty.py."""
    return np.flatnonzero((d["end"] >= 4 * year - 1) & (d["end"] < 4 * year + 3))


# ---------------------------------------------------------------- samples and whole series

def export():
    """The samples of PTAH and, by economy, its series at every quarter."""
    import inputs as ip
    import pandas as pd

    d = ip.data("D")
    names = [*cm.CHANNELS, *ip.ARMS["D"]]
    panel = pd.read_csv(cm.CACHE / "ilostat/panel.csv").set_index(["country", "quarter"])
    s = panel[[c for c in names if c not in ip.FLOWS + ip.FURTHER]].join(ip.series()[list(ip.FLOWS)]).join(ip.ol.series()[list(ip.FURTHER)])[names]
    out = {}
    for i, n in enumerate(d["names"]):
        v = s.loc[str(n)].sort_index()
        out |= {f"first{i}": v.index[0], f"series{i}": v.reindex(range(v.index[0], v.index[-1] + 1)).to_numpy(float)}
    STORE.mkdir(exist_ok=True)
    np.savez(DATA, **{k: np.asarray(d[k]) for k in KEYS}, **out)


def samples():
    return dict(np.load(DATA))


def task(table, first, origin, every):
    """What Chronos-2 receives at an origin: the total rate from its first value and, if `every`, the other series seen by then."""
    v = table[:origin - first + 1]
    v = v[np.flatnonzero(np.isfinite(v[:, 0]))[0]:].astype("float32")
    out = {"target": v[:, 0]}
    other = {f"s{j}": v[:, j] for j in range(1, v.shape[1]) if np.isfinite(v[:, j]).any()}
    return out | ({"past_covariates": other} if every and other else {})


def alike(given):
    """Positions of the tasks with the same past covariates: Chronos-2 takes one set of names in each call."""
    out = {}
    for i, g in enumerate(given):
        out.setdefault(tuple(g.get("past_covariates", ())), []).append(i)
    return list(out.values())


# ---------------------------------------------------------------- forecasts

def mixer(d, year, seed, every):
    import nets
    import torch

    torch.set_num_threads(1)
    p, idx, mode = cm.fold(d, year), served(d, year), "x" if every else "u"
    chosen = nets.train(d, "tsmixer", mode, seed, p["inner"], p["valid"], EPOCHS)[1]
    net, _, stats, s = nets.train(d, "tsmixer", mode, seed, p["train"], None, chosen)
    net.eval()
    with torch.no_grad():
        out = net(*nets.tensors(d, idx, stats, every)[0])[:, 0].numpy()
    return idx, out * s[d["country"][idx]][:, None]


def table(d, year, _, every):
    import tables

    warnings.filterwarnings("ignore")
    idx = served(d, year)
    return idx, tables.fit_predict("tabicl", every, d, cm.fold(d, year)["train"], idx, device=DEVICE, use_amp=False)  # full precision, as on the CPU


def by_year(f, seeds, jobs):
    from joblib import Parallel, delayed

    d, out = samples(), {}
    for mode in ("x", "u"):
        got = Parallel(jobs)(delayed(f)(d, y, s, mode == "x") for y in YEARS[::-1] for s in seeds)
        out[mode] = np.zeros(d["y"].shape) * np.nan
        for i in range(0, len(got), len(seeds)):
            out[mode][got[i][0]] = np.mean([p for _, p in got[i:i + len(seeds)]], 0)
        print(mode, flush=True)
    return out


def chronos():
    import torch
    from chronos import BaseChronosPipeline

    torch.set_num_threads(16)
    d, out = samples(), {}
    idx = np.concatenate([served(d, y) for y in YEARS])
    pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map=DEVICE)
    for mode in ("x", "u"):
        given = [task(d[f"series{c}"], int(d[f"first{c}"]), e, mode == "x") for c, e in zip(d["country"][idx], d["end"][idx])]
        last = d["x"][idx, -1, 0]
        assert np.allclose([g["target"][-1] for g in given], last, atol=1e-4)
        out[mode] = np.zeros(d["y"].shape) * np.nan
        for at in alike(given):
            q = pipe.predict_quantiles([given[i] for i in at], prediction_length=cm.H, quantile_levels=[.5])[0]
            out[mode][idx[at]] = np.array([a[0, :, 0].cpu().numpy() for a in q]) - last[at, None]
    return out


# ---------------------------------------------------------------- limits at 5% and 95%

def table_limits(d, year):
    """Quantiles of TabICLv2 with every series, as changes from the last rate; the median repeats the forecast of `table`."""
    import tables
    from tabicl import TabICLRegressor

    warnings.filterwarnings("ignore")
    idx, (tr, y) = served(d, year), cm.fold(d, year)["train"]
    s = cm.scales(d, tr, y)
    a, stats = tables.features(d, tr, None, True, s)
    b, t, out = tables.features(d, idx, stats, True, s)[0], y[tr] / s[d["country"][tr]][:, None], []
    for h in range(cm.H):
        ok = ~np.isnan(t[:, h])
        fit = TabICLRegressor(n_estimators=4, device=DEVICE, use_amp=False, random_state=0, n_jobs=1).fit(a[ok], t[ok, h])
        out.append(fit.predict(b, output_type="quantiles", alphas=list(LIMITS)))
    return idx, np.stack(out, 1) * s[d["country"][idx]][:, None, None]


def limits(kind):
    """[sample, horizon, quantile] of one of the two pre-trained forecasters, for the years of the table of intervals."""
    d = samples()
    out = np.full((*d["y"].shape, len(LIMITS)), np.nan)
    if kind == "tabicl":
        from joblib import Parallel, delayed

        for idx, q in Parallel(int(os.environ.get("JOBS", 1)))(delayed(table_limits)(d, y) for y in LIMIT_YEARS):
            out[idx] = q
        return out
    import torch
    from chronos import BaseChronosPipeline

    torch.set_num_threads(int(os.environ.get("JOBS", 1)))
    idx = np.concatenate([served(d, y) for y in LIMIT_YEARS])
    given = [task(d[f"series{c}"], int(d[f"first{c}"]), e, True) for c, e in zip(d["country"][idx], d["end"][idx])]
    pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map=DEVICE)
    for at in alike(given):
        q = pipe.predict_quantiles([given[i] for i in at], prediction_length=cm.H, quantile_levels=list(LIMITS))[0]
        out[idx[at]] = np.array([v[0].cpu().numpy() for v in q]) - d["x"][idx[at], -1, 0][:, None, None]
    return out


# ---------------------------------------------------------------- reading

def levels(mode):
    """{forecaster: {"economy|origin": levels}}."""
    d = samples()
    keys = [f"{d['names'][c]}|{e}" for c, e in zip(d["country"], d["end"])]
    out = {}
    for n, f in NAMES.items():
        v = np.load(STORE / f"{f}.npz")[mode] + d["x"][:, -1, :1]
        out[n] = {k: a for k, a in zip(keys, v) if np.isfinite(a).all()}
    return out


def tests(v):
    """Errors, ranks and tests of PTAH against all the others of a view {forecaster: {origin: error}}."""
    return ps.view(v, list(v))


def read():
    import accuracy as ac

    more, alone = levels("x"), {f"{n}, total rate only": f for n, f in levels("u").items()}
    a = ac.read(more)
    s = json.loads((ps.STORE / "sister.json").read_text())
    y = s["outcomes"]
    e = ac.errors(ac.levels() | s["path"] | more | alone, y)
    one = {m: {k: v[0] for k, v in e[m].items()} for m in e if m not in s["one quarter"]} | {m: {k: abs(v - y[k][0]) for k, v in f.items() if k in y} for m, f in s["one quarter"].items()}
    held, ranked = ac.views(e, one), ["PTAH", *s["path"], *NAMES]
    out = {"held out": {v: tests({m: t[m] for m in ranked}) for v, t in held.items()},
           "family of eight": {v: tests({m: t[m] for m in ranked if m not in NAMES})["against PTAH"] for v, t in held.items()},
           "by horizon": {m: np.mean([v for v in e[m].values() if np.isfinite(v).all()], 0).tolist() for m in ranked},
           "total rate only": {v: {m: {"error": ac.mean(t[m]), "18 series minus it": ac.minus(t[m.split(",")[0]], t[m]), "PTAH minus it": ac.minus(t["PTAH"], t[m])} for m in alone} for v, t in held.items()}}
    before = ac.views(ac.errors({"PTAH": ac.levels()["PTAH"]} | s["development"] | more, s["development outcomes"]))
    out["to 2022"] = {v: {"cells": len((c := ac.common(t))["PTAH"]), "error": {m: ac.mean(x) for m, x in c.items()}, "PTAH minus": {m: ac.minus(c["PTAH"], x) for m, x in c.items() if m != "PTAH"}} for v, t in before.items()}
    return out | {k: a[k] for k in ("by economy", "by group", "by period")} | {"differences": a["held out"], "intervals": coverage()}


def beside():
    """PTAH with its 26 series against every other forecaster with the inputs of the first version, which most of them forecast better with, and
    each forecaster against its own first version (rule L292)."""
    global STORE
    import accuracy as ac

    first, mine = cm.CACHE.parent / "oe1-r05", (STORE, ps.STORE, globals()["coverage"])
    own = levels("x") | json.loads((ps.STORE / "sister.json").read_text())["path"]
    STORE, ps.STORE = first / STORE.name, first / ps.STORE.name
    globals()["coverage"] = dict
    try:
        out, old = read(), json.loads((ps.STORE / "sister.json").read_text())
        was = levels("x") | old["path"]
    finally:
        STORE, ps.STORE, globals()["coverage"] = mine
    e_new, e_old = ac.errors(own, old["outcomes"]), ac.errors(was, old["outcomes"])
    keep = {k: out[k] for k in ("held out", "by horizon", "by period")}
    keep["own change"] = {}
    for m in own:
        cells = [k for k in e_new[m] if k in e_old[m] and np.isfinite(e_new[m][k]).all() and np.isfinite(e_old[m][k]).all()]
        a, b = ({k: float(np.mean(e[m][k])) for k in cells} for e in (e_new, e_old))
        keep["own change"][m] = {"cells": len(cells), "first": ac.mean(b), "with GDP and prices": ac.mean(a), "difference": ac.minus(a, b)}
    return keep


def coverage():
    """Coverage, width and score of the own limits of the two pre-trained forecasters on the cells of the table of intervals."""
    import uncertainty as un

    _, p, _, lim, _, views, _ = un.read()
    d = samples()
    of = {f"{d['names'][c]}|{e}": i for i, (c, e) in enumerate(zip(d["country"], d["end"]))}
    row, out = np.array([of[k] for k in p["key"]]), {}
    for view in ("choice", "held out"):
        i, h = np.nonzero(views[view])
        due, base = p["end"][i] + h + 1, un.score(*lim["U6"], p["y"])[i, h]
        out[view] = {"PTAH": un.summary(p, lim["U6"], views[view])}
        for n in ("TabICLv2", "Chronos-2"):
            q = np.load(STORE / f"{NAMES[n]}-limits.npy")[row]
            assert np.isfinite(q[i, h]).all()
            gap = base - un.score(q[..., 0], q[..., 2], p["y"])[i, h]
            out[view][n] = un.summary(p, (q[..., 0], q[..., 2]), views[view]) | {"PTAH minus it, score": {"value": float(gap.mean()), "both": un.resampled(gap, p["country"][i], due)}}
    return out


def show(out):
    r = lambda v: np.round(v, 3).tolist()  # noqa: E731
    for v, t in out["held out"].items():
        print(f"\n{v}: Friedman {t['friedman']:.2g}")
        for m, e in sorted(t["mae"].items(), key=lambda q: q[1]):
            x, old = t["against PTAH"].get(m), out["family of eight"][v].get(m)
            print(f"{m:20s} {e:.3f} rank {t['mean rank'][m]:.2f}", "" if x is None else f"PTAH minus {x['difference']:+.3f} econ {r(x['economies resampled'])} quart {r(x['quarters resampled'])} lower in {x['lower in']} Holm {x['wilcoxon holm']:.3f}" + (f" (of eight {old['wilcoxon holm']:.3f})" if old else ""))
        for m, x in out["total rate only"][v].items():
            print(f"{m:32s} {x['error']:.3f}; 18 series minus it {x['18 series minus it']['value']:+.3f} {r(x['18 series minus it']['economies'])}; PTAH minus it {x['PTAH minus it']['value']:+.3f} {r(x['PTAH minus it']['economies'])}")
    print("\nby horizon", {m: r(v) for m, v in out["by horizon"].items()})
    for v, t in out["by period"].items():
        print("\nperiods, " + v)
        for p, q in t.items():
            print(p, q["cells"], {m: round(x, 3) for m, x in q["error"].items()})
            print("    ", {m: [r(q["PTAH minus"][m]["value"]), r(q["PTAH minus"][m]["economies"])] for m in NAMES})


if __name__ == "__main__":
    what, began = sys.argv[1], time.time()
    if what == "data":
        export()
    elif what == "read":
        out = read()
        (HERE / "modern.json").write_text(json.dumps(out, indent=1) + "\n")
        show(out)
    elif what == "beside":
        (HERE / "modern-beside.json").write_text(json.dumps(out := beside(), indent=1) + "\n")
        for v, t in out["held out"].items():
            print(v, *(f"\n  {m:18s} {e:.3f} Holm {t['against PTAH'][m]['wilcoxon holm']:.3f} PTAH minus {t['against PTAH'][m]['difference']:+.3f} {np.round(t['against PTAH'][m]['economies resampled'], 3).tolist()} {np.round(t['against PTAH'][m]['quarters resampled'], 3).tolist()}" if m != "PTAH" else f"\n  PTAH {e:.3f}" for m, e in sorted(t["mae"].items(), key=lambda q: q[1])))
        for m, q in out["own change"].items():
            print(m, q["cells"], round(q["first"], 3), round(q["with GDP and prices"], 3), q["difference"])
    elif what.endswith("-limits"):
        np.save(STORE / f"{what}.npy", limits(what.split("-")[0]))
        print(what, round(time.time() - began), "s", flush=True)
    else:
        np.savez(STORE / f"{what}.npz", **{"tsmixer": lambda: by_year(mixer, SEEDS, 18), "tabicl": lambda: by_year(table, (0,), int(os.environ.get("JOBS", 1))), "chronos": chronos}[what]())
        print(what, round(time.time() - began), "s", flush=True)
