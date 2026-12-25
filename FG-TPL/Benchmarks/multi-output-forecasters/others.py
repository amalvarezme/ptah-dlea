"""Comparators of the sister paper explained with the method of this one: its pooled LSTNet and its pooled ridge.  Rule in the task log (L147), fixed before running.

others.py export SISTER YEAR [YEAR ...]   in the environment of the sister repository (read only): refits by its own code; weights in the cache
others.py run                             parts of LSTNet (three seeds) and of the ridge.  PYTHONPATH=../../../src
The readings are in full.py.

SARIMA needs no run of its own: its parts are those that adopted.py takes for the half of PSANH.  The ridge has country effects by season from 2023 on
and none before, as the sister paper fitted it in each period; both are fixed for a case and linear in the window."""
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import adopted as ad
import numpy as np

STORE, MEMBERS = ad.STORE, (*map(str, ad.SEEDS), "ridge")


def export(root, year):
    """Weights of the fold and the distance of its forecasts to the stored ones."""
    import csv

    root = Path(root)
    sys.path.insert(0, str(root / "implementations/unemployment-forecast/src"))
    from Unemployment_Forecast import combined as C
    from Unemployment_Forecast import families as F
    from Unemployment_Forecast import heldout as H

    ns = H.pipeline(F.cutoff_of(year))
    ns.torch.set_num_threads(1)
    m, sz, ls, d = ns.m, ns.sz, ns.lstnet, ns.sz.prepare()
    if year < 2023:
        sys.path.insert(0, str(root / "datasets/path-pilot"))
        import pilot
    s = C.setup(ns, d, year) if year >= 2023 else pilot.setup(d, year)
    ev, out, stored = s["ev"], {}, np.load(STORE / f"model-{year}.npz")
    assert np.array_equal(stored["mean"], s["stats"][0][:-3]) and np.array_equal(stored["end"], [d["keys"][k][1] for k in ev])
    for seed in ad.SEEDS:
        _, n = ls.fit(d, s["itr"], s["y_in"], s["iva"], s["y_tr"], s["istats"], seed, 300)
        net, _ = ls.fit(d, s["tr"], s["y_tr"], None, None, s["stats"], seed, n)
        net.eval()
        with ns.torch.no_grad():
            out[f"forecast|{seed}"] = net(ls.inputs(d, ev, s["stats"], d["y"])[0]).numpy()
        out |= {f"{seed}|{k}": v.numpy() for k, v in net.state_dict().items()}
    if year >= 2023:
        error = lambda l: np.nanmean(np.abs(sz.ridge_seasonal_predict(d, s["iva"], s["istats"], sz.ridge_seasonal(d, s["itr"], s["istats"], s["y_in"], l)) - s["y_tr"][s["iva"]]))  # noqa: E731, E741
        w = sz.ridge_seasonal(d, s["tr"], s["stats"], s["y_tr"], min(m.RIDGE, key=error))
        out["forecast|ridge"] = sz.ridge_seasonal_predict(d, ev, s["stats"], w)
    else:
        w = [s["W"][:, [h]] for h in range(4)]
        out["forecast|ridge"] = m.ridge_features(d, ev, s["stats"], sz.KIND)[0] @ s["W"]
    window = m.design(d, ev, s["stats"])[0].reshape(len(ev), -1)
    out["ridge|slopes"] = np.stack([q[1:1 + window.shape[1], 0] for q in w], 1)
    out["ridge|constant"] = out["forecast|ridge"] - window @ out["ridge|slopes"]
    names, off = {**{str(k): ("LSTNet", k) for k in ad.SEEDS}, "ridge": ("Ridge", 0)}, {}
    if year >= 2023:
        z, base = np.load(H.RESULTS / "e30" / "folds" / f"{year}.npz"), d["base"][ev][:, None]
        off = {k: np.abs(z[f"{n}|{q}"] - base - out[f"forecast|{k}"]).max() for k, (n, q) in names.items()}
    else:
        at, off = {d["keys"][k]: i for i, k in enumerate(ev)}, dict.fromkeys(names, 0.)
        back = {v: k for k, v in names.items()}
        for file in ("lstnet", "comparators"):
            for r in csv.DictReader(open(root / f"datasets/path-pilot/runs/{file}-{year}.csv")):
                if (k := back.get((r["model"], int(r["seed"])))) is not None:
                    i = at[r["country"], int(r["origin"])]
                    off[k] = max(off[k], abs(float(r["pred"]) - d["base"][ev[i]] - out[f"forecast|{k}"][i, int(r["h"]) - 1]))
    out["largest distance to the stored forecasts"] = np.array([off[k] for k in names])
    np.savez(STORE / f"rivals-{year}.npz", **out)
    print(year, len(ev), "cases, distance", {k: float(v) for k, v in off.items()}, flush=True)


def model(year):
    """Cases, scales and flags of the fold with the weights of these forecasters."""
    m = ad.model(year)
    return {k: m[k] for k in ("economy", "end", "country", "group", "flags", "features", "mean", "scale")} | dict(np.load(STORE / f"rivals-{year}.npz"))


def lstnet(d, m, seed):
    import torch

    w = {k.split("|")[1]: torch.tensor(m[k]) for k in m if k.startswith(f"{seed}|")}
    states, own = ad.recurrent(w, ""), [str(f) for f in m["features"]].index("une15")
    return ad.along(d, m, lambda z, r: states(z) @ w["head.weight"].T + w["head.bias"] + z[:, -4:, own] @ w["ar.weight"].T + w["ar.bias"])


def ridge(d, m):
    import torch

    slopes, constant = (torch.tensor(m[f"ridge|{k}"], dtype=torch.float32) for k in ("slopes", "constant"))
    return ad.along(d, m, lambda z, r: constant[r] + z.reshape(len(z), -1) @ slopes)


def run(year, member, third):
    """Parts of one forecaster at the third quarters of a year, or at the first and second."""
    import wide as wd

    warnings.filterwarnings("ignore")
    file = STORE / f"{year}-{'ridge' if member == 'ridge' else f'lstnet{member}'}-{'third' if third else 'others'}.npz"
    if file.exists():
        return
    d, m = ad.samples(), model(year)
    idx = ad.cases(d, m, year, third)
    f, path = ridge(d, m) if member == "ridge" else lstnet(d, m, int(member))
    np.savez(file, **wd.explain(d, year, (2,) if third else (0, 1), idx, wd.layout("D"), f, path, wd.FILLINGS if third else wd.FILLINGS[:1], 4096))
    print(file.name, flush=True)


def load(which=("third",), years=ad.YEARS):
    """{"LSTNet", "ridge", "SARIMA"}: each {"idx", "mean": {filling, path, base, forecast}}, by origin and then by year, as `adopted.load`; SARIMA only where it has a forecast."""
    p = ad.load(which, years)
    out = {"SARIMA": ad.pick({"idx": p["idx"], "mean": p["sarima"]}, p["idx"][p["has"]])}
    for name, members in (("LSTNet", [f"lstnet{k}" for k in ad.SEEDS]), ("ridge", ["ridge"])):
        by = [[np.load(STORE / f"{y}-{m}-{w}.npz") for w in which for y in years] for m in members]
        keys = [k for k in by[0][0].files if k not in ("idx", "flows") and all(k in a.files for a in by[0])]
        out[name] = {"idx": np.concatenate([a["idx"] for a in by[0]]), "mean": {k: np.mean([np.concatenate([a[k] for a in q]) for q in by], 0) for k in keys}}
    return out


if __name__ == "__main__":
    if sys.argv[1] == "export":
        for y in sys.argv[3:]:
            export(sys.argv[2], int(y))
    elif sys.argv[1] == "run":
        from joblib import Parallel, delayed

        Parallel(int(os.environ.get("JOBS", 18)))(delayed(run)(y, m, t) for t in (True, False) for m in MEMBERS[::-1] for y in [*ad.YEARS][::-1])
    else:
        raise SystemExit(__doc__)
