"""Forecasters on the whole past of each economy: SARIMA (main environment) and Chronos-2 (environment with that package), without training.

python series.py OUT.npz sarima|chronos      Chronos-2: "/u" the rate, "/x" the other series as past covariates, "/m" all as targets."""
import sys

import common as cm
import numpy as np
import pandas as pd


def pasts(d):
    df = pd.read_csv(cm.CACHE / "ilostat/panel.csv")
    s = {c: g.set_index("quarter").sort_index()[cm.CHANNELS] for c, g in df.groupby("country")}
    idx = np.flatnonzero(np.isin(d["end"] // 4, [*cm.DEV, *cm.TEST]))
    return idx, [s[d["names"][d["country"][i]]].loc[:d["end"][i]].pipe(lambda q: q.reindex(range(q.index[0], q.index[-1] + 1))) for i in idx]


def sarima(past):
    from FG_TPL import comparators

    v = past.une15.dropna().values
    return comparators.predict_local_sarima_changes([v], horizon=cm.H)[0]


if __name__ == "__main__":
    out, kind = sys.argv[1:3]
    d = cm.load()
    idx, past = pasts(d)
    pred = {}
    put = lambda n, p: pred.setdefault(n, np.full((1, *d["y"].shape), np.nan)).__setitem__((0, idx), p)
    if kind == "sarima":
        from joblib import Parallel, delayed

        put("sarima", np.array(Parallel(12)(delayed(sarima)(p) for p in past)))
    else:
        import torch
        from chronos import BaseChronosPipeline

        torch.set_num_threads(16)
        pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
        col = lambda p, c: p[c].values.astype("float32")
        last = np.array([p.une15.iloc[-1] for p in past])
        inputs = {"chronos2/u": [{"target": col(p, "une15")} for p in past],
                  "chronos2/x": [{"target": col(p, "une15"), "past_covariates": {c: col(p, c) for c in cm.CHANNELS[1:]}} for p in past],
                  "chronos2/m": [{"target": np.stack([col(p, c) for c in cm.CHANNELS])} for p in past]}
        for n, x in inputs.items():
            q = pipe.predict_quantiles(x, prediction_length=cm.H, quantile_levels=[.5])[0]
            put(n, np.array([a[0, :, 0].numpy() for a in q]) - last[:, None])
    np.savez(out, **{n.replace("/", "__"): p for n, p in pred.items()})
