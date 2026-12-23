"""Development years only: combinations, paired differences, and how much each forecast moves when the extra inputs enter."""
import common as cm
import numpy as np
import score as sc

COMBINE = {"mean3": ("tabicl", "trees", "timexer"), "mean2": ("tabicl", "trees")}


def with_combinations(pred):
    for n, parts in COMBINE.items():
        for m in ("u", "x"):
            pred[f"{n}/{m}"] = np.mean([pred[f"{p}/{m}"] for p in parts], 0)
    return pred


if __name__ == "__main__":
    d, pred = cm.load(), with_combinations(sc.predictions(cm.CACHE / "multi-output"))
    m = np.isin(d["end"] // 4, [*cm.DEV])
    print("chronos2 x and m, largest difference", np.nanmax(np.abs(pred["chronos2/x"] - pred["chronos2/m"])[m]))
    out, err, n = sc.table(pred, d, cm.DEV)
    for k in ("mean3/x", "mean3/u", "mean2/x", "mean2/u", "tabicl/x", "trees/x", "timexer/x", "sarima"):
        g = out[k].get("minus_rate_only", {}).get("path")
        print(f"{k:10}", " ".join(f"{e:.3f}" for e in out[k]["mae"]), "vs /u", g and [round(e, 3) for e in g])
    for a, b in (("mean3/x", "tabicl/x"), ("mean3/x", "trees/x"), ("mean2/x", "tabicl/x"), ("mean3/x", "sarima"), ("mean3/x", "ridge/u"), ("mean3/x", "trees/u"), ("tabicl/x", "trees/x")):
        print(a, "minus", b, {h: [round(e, 3) for e in sc.interval(err[a][:, j] - err[b][:, j])] for h, j in (("h1", 0), ("h4", 3), ("path", 4))})
    print("share of the forecast's spread that moves with the extra inputs")
    for k in ("tabicl", "trees", "timexer", "lstnet", "tsmixer", "ridge", "chronos2", "mean3"):
        a, b = pred[k + "/x"][m], pred[k + "/u"][m]
        print(f"{k:9}", [round(float(np.nanstd(a[:, h] - b[:, h]) / np.nanstd(a[:, h])), 2) for h in range(4)])
    by = {}
    for r in d["regions"]:
        w = np.array([d["region"][d["country"] == c][0] == d["regions"].index(r) for c in np.unique(d["country"][m])])
        by[r] = {k: [round(float(e), 3) for e in (err[k + "/x"][w, 4].mean(), err[k + "/u"][w, 4].mean())] for k in ("tabicl", "trees", "mean3")} | {"economies": int(w.sum())}
    print("path error by region, with and without the extra inputs", *by.items(), sep="\n ")
    calm = m & ~np.isin(d["end"] // 4, [2019, 2020])
    for name, w in (("without origins of 2019-2020", calm), ("origins of 2019-2020", m & ~calm)):
        e = {k: sc.by_economy(np.where(np.isfinite(d["y"][w]), np.abs(pred[k][w] - d["y"][w]), np.nan), d["country"][w])[:, 4] for k in ("tabicl/x", "tabicl/u", "trees/x", "trees/u", "mean3/x", "mean3/u")}
        print(name, {k: round(float(np.nanmean(v)), 3) for k, v in e.items()}, "mean3 x-u", [round(q, 3) for q in sc.interval(e["mean3/x"] - e["mean3/u"])])
