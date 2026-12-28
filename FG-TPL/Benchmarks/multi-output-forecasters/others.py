"""Comparators of the sister paper explained with the method of this one: its pooled LSTNet and its pooled ridge.  Rule in the task log (L147), fixed before running.

others.py export SISTER YEAR [YEAR ...]   refits by the code of the sister repository (read only) with GDP and prices (sister_macro.py); weights and forecasts
                                          in the cache oe1-r06.  JOBS years at once; a year on disk is kept
others.py run                             parts of LSTNet (three seeds) and of the ridge.  PYTHONPATH=../../../src
The readings are in full.py.

SARIMA needs no run of its own: its parts are those that adopted.py takes for the half of PSANH.  The ridge has country effects by season from 2023 on
and none before, as the sister paper fitted it in each period; both are fixed for a case and linear in the window."""
import os
import sys
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
import adopted as ad
import numpy as np
import sister_macro as sm

STORE, MEMBERS = ad.STORE, (*map(str, ad.SEEDS), "ridge")


def fit(root, year, on=True, seeds=ad.SEEDS):
    """Weights and forecasts of the pooled LSTNet and ridge of the fold, refitted with GDP and prices unless `on` is False."""
    with sm.fold(root, year, on) as q:
        ns, d, s = q.ns, q.d, q.s
        m, sz, ls = ns.m, ns.sz, ns.lstnet
        ev, out = s["ev"], {}
        for seed in seeds:
            _, n = ls.fit(d, s["itr"], s["y_in"], s["iva"], s["y_tr"], s["istats"], seed, 300)
            net, _ = ls.fit(d, s["tr"], s["y_tr"], None, None, s["stats"], seed, n)
            net.eval()
            with ns.torch.no_grad():
                out[f"forecast|{seed}"] = net(ls.inputs(d, ev, s["stats"], d["y"])[0]).numpy()
            out |= {f"{seed}|{k}": v.numpy() for k, v in net.state_dict().items()}
        if q.pilot is None:
            error = lambda l: np.nanmean(np.abs(sz.ridge_seasonal_predict(d, s["iva"], s["istats"], sz.ridge_seasonal(d, s["itr"], s["istats"], s["y_in"], l)) - s["y_tr"][s["iva"]]))  # noqa: E731, E741
            w = sz.ridge_seasonal(d, s["tr"], s["stats"], s["y_tr"], min(m.RIDGE, key=error))
            out["forecast|ridge"] = sz.ridge_seasonal_predict(d, ev, s["stats"], w)
        else:
            w = [s["W"][:, [h]] for h in range(4)]
            out["forecast|ridge"] = m.ridge_features(d, ev, s["stats"], sz.KIND)[0] @ s["W"]
        window = m.design(d, ev, s["stats"])[0].reshape(len(ev), -1)
        out["ridge|slopes"] = np.stack([p[1:1 + window.shape[1], 0] for p in w], 1)
        out["ridge|constant"] = out["forecast|ridge"] - window @ out["ridge|slopes"]
    return out


def export(root, year):
    file = STORE / f"rivals-{year}.npz"
    if file.exists():
        return
    out = fit(root, year)
    sm.save(file, **out)
    print(file.name, len(out["forecast|ridge"]), "cases", flush=True)


def model(year):
    """Cases, scales and flags of the fold with the weights of these forecasters."""
    m = ad.model(year)
    return {k: m[k] for k in ("economy", "end", "country", "group", "flags", "features", "mean", "scale")} | dict(np.load(STORE / f"rivals-{year}.npz"))


def lstnet(d, m, seed):
    import torch

    def make():
        w = {k.split("|")[1]: torch.tensor(m[k]) for k in m if k.startswith(f"{seed}|")}
        states, own = ad.recurrent(w, ""), [str(f) for f in m["features"]].index("une15")
        return lambda z, r: states(z) @ w["head.weight"].T + w["head.bias"] + z[:, -4:, own] @ w["ar.weight"].T + w["ar.bias"]
    return ad.along(d, m, make)


def ridge(d, m):
    import torch

    def make():
        slopes, constant = (torch.tensor(m[f"ridge|{k}"], dtype=torch.float32) for k in ("slopes", "constant"))
        return lambda z, r: constant[r] + z.reshape(len(z), -1) @ slopes
    return ad.along(d, m, make)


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
    import wide as wd

    p = ad.load(which, years)
    out = {"SARIMA": ad.pick({"idx": p["idx"], "mean": p["sarima"]}, p["idx"][p["has"]])}
    for name, members in (("LSTNet", [f"lstnet{k}" for k in ad.SEEDS]), ("ridge", ["ridge"])):
        by = [ad.drawn([f"{y}-{m}" for y in years], which) for m in members]
        out[name] = {"idx": by[0]["idx"], "mean": wd.pooled({k: np.mean([q[k] for q in by], 0) for k in by[0] if k not in ("idx", "flows")})}
    return out


if __name__ == "__main__":
    if sys.argv[1] == "export":
        sm.parallel([(export, sys.argv[2], int(y)) for y in sys.argv[3:]])
    elif sys.argv[1] == "run":
        from joblib import Parallel, delayed

        Parallel(int(os.environ.get("JOBS", 18)))(delayed(run)(*j) for j in ad.named([(y, m, t) for t in (True, False) for m in MEMBERS[::-1] for y in [*ad.YEARS][::-1]]))
    else:
        raise SystemExit(__doc__)
