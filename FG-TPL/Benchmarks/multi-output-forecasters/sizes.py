"""Numbers that each forecaster of the comparison holds, counted in the models fitted for 2024.  Rule in the task log (L268).

sizes.py sister SISTER   boosting, ridge and local linear refitted by the code of the sister repository (read only) with GDP and prices
sizes.py pretrained      in the environment with `tabicl`: weights of TabICLv2 and Chronos-2 in the local copy of the hub
sizes.py read            main environment; writes sizes.json

A tree counts a value for each leaf, and a variable and a threshold for each split.  Scales, seasons and other statistics are left out."""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import sister_macro as sm

HERE, YEAR = Path(__file__).resolve().parent, 2024
STORE = sm.CACHE / "multi-output-sizes"


def forest(models):
    """Leaves and parameters of histogram boosting models."""
    trees = [t for m in models for step in m._predictors for t in step]
    leaves = sum(int(t.nodes["is_leaf"].sum()) for t in trees)
    return {"trees": len(trees), "leaves": leaves, "parameters": leaves + 2 * sum(int((1 - t.nodes["is_leaf"].astype(int)).sum()) for t in trees)}


def sister(root):
    with sm.fold(root, YEAR) as q:
        ns, d, s, F = q.ns, q.d, q.s, q.F
        ridge = ns.sz.ridge_seasonal(d, s["tr"], s["stats"], s["y_tr"], ns.m.RIDGE[0])
        fits, solve = [], ns.m.np.linalg.lstsq
        ns.m.np.linalg.lstsq = lambda a, b, **k: fits.append(a.shape[1]) or solve(a, b, **k)  # the local linear returns forecasts only
        try:
            sm.local_linear(ns.m, d, s["tr"], s["ev"])
        finally:
            ns.m.np.linalg.lstsq = solve
        return {"Gradient boosting": forest(F.fit_boosting(ns, d, s["tr"], s["y_tr"], s["stats"])), "Pooled ridge": {"parameters": int(sum(w.size for w in ridge))},
                "Local linear": {"fits": len(fits), "parameters": sum(fits)}, "windows with a target": len(s["tr"])}


def pretrained():
    import torch
    from safetensors import safe_open

    out, hub = {}, Path(os.environ["HF_HOME"])
    for f in hub.glob("hub/*/snapshots/*/tabicl-regressor-v2*.ckpt"):
        out["TabICLv2"] = {"file": f.name, "parameters": sum(v.numel() for v in torch.load(f, map_location="cpu", weights_only=True)["state_dict"].values())}
    for f in hub.glob("hub/models--amazon--chronos-2/snapshots/*/model.safetensors"):
        with safe_open(f, "pt") as s:
            out["Chronos-2"] = {"file": f.name, "parameters": sum(s.get_tensor(k).numel() for k in s.keys())}
    return out


def read():
    import adopted as ad
    import common as cm
    import inputs as ip
    import nets
    import numpy as np
    import others as ot
    import tables
    from sklearn.ensemble import HistGradientBoostingRegressor

    d = ip.data("D")
    train = cm.fold(d, YEAR)["train"]
    size = lambda kind: sum(p.numel() for p in nets.train(d, kind, "x", 0, train, None, 1)[0].parameters())  # noqa: E731
    fitted, fit = [], HistGradientBoostingRegressor.fit
    HistGradientBoostingRegressor.fit = lambda m, *a, **k: fitted.append(fit(m, *a, **k)) or fitted[-1]
    tables.fit_predict("trees", True, d, train, train[0][:1])
    HistGradientBoostingRegressor.fit = fit
    ours, seeds = forest(fitted), len(nets.SEEDS)
    a, b = ad.model(YEAR), ot.model(YEAR)
    held = lambda z, seed: int(sum(z[k].size for k in z if k.startswith(f"{seed}|")))  # noqa: E731
    lines = len({c for c, ok in zip(a["economy"], np.isfinite(a["sarima"]).all(1)) if ok})
    sarima = {"economies": lines, "parameters": 5 * cm.H * lines}  # constant, two slopes and two autoregressive terms, estimated again for each step
    out = {"PTAH": {"trees": ours, "one network": size("timexer"), "networks": seeds}, "PSANH": {"one network": held(a, ad.SEEDS[0]), "networks": len(ad.SEEDS), "SARIMA": sarima["parameters"]},
           "SARIMA": sarima, "TSMixer": {"one network": size("tsmixer"), "networks": seeds}, "Pooled LSTNet": {"one network": held(b, ad.SEEDS[0]), "networks": len(ad.SEEDS)}, "Persistence": {"parameters": 0}, "Seasonal naive": {"parameters": 0}}
    out["PTAH"]["parameters"] = ours["parameters"] + seeds * out["PTAH"]["one network"]
    out["PSANH"]["parameters"] = sarima["parameters"] + len(ad.SEEDS) * out["PSANH"]["one network"]
    for k in ("TSMixer", "Pooled LSTNet"):
        out[k]["parameters"] = out[k]["networks"] * out[k]["one network"]
    for f in ("sister", "pretrained"):
        out |= json.loads((STORE / f"{f}.json").read_text())
    out["windows with a target"] = {"here": len(train[0]), "sister": out.pop("windows with a target"), "targets here": int(np.isfinite(train[1][train[0]]).sum())}
    (HERE / "sizes.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "read":
        read()
    else:
        STORE.mkdir(parents=True, exist_ok=True)
        got = sister(sys.argv[2]) if sys.argv[1] == "sister" else pretrained()
        (STORE / f"{sys.argv[1]}.json").write_text(json.dumps(got))
        print(got)
