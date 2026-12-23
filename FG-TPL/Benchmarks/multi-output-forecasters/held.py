"""Origins of 2022-2025, read once for the forecaster chosen on 2012-2021 (mean3/x), its parts and the references."""
import json

import choose
import common as cm
import numpy as np
import score as sc

NAMES = ["mean3/x", "mean3/u", "tabicl/x", "tabicl/u", "trees/x", "trees/u", "timexer/x", "timexer/u", "ridge/x", "ridge/u", "lstnet/x", "lstnet/u", "chronos2/x", "chronos2/u", "sarima", "no_change", "seasonal_naive"]

if __name__ == "__main__":
    d, pred = cm.load(), choose.with_combinations(sc.predictions(cm.CACHE / "multi-output"))
    res = {}
    for part, years in (("dev", cm.DEV), ("test", cm.TEST)):
        out, err, n = sc.table(pred, d, years, NAMES if part == "test" else None)
        res[part] = {"origins": n, "models": out, "mean3/x_minus": {b: {h: sc.interval(err["mean3/x"][:, j] - err[b][:, j]) for h, j in (("h1", 0), ("h2", 1), ("h3", 2), ("h4", 3), ("path", 4))} for b in NAMES if b != "mean3/x"}}
    json.dump(res, open("summary.json", "w"), indent=1)
    print("test", res["test"]["origins"])
    for k, v in sorted(res["test"]["models"].items(), key=lambda q: q[1]["mae"][-1]):
        g = res["test"]["mean3/x_minus"].get(k)
        print(f"{k:15}", " ".join(f"{e:.3f}" for e in v["mae"]), g and ("mean3/x minus it: path " + " ".join(f"{e:+.3f}" for e in g["path"]) + "  h1 " + " ".join(f"{e:+.3f}" for e in g["h1"]) + "  h4 " + " ".join(f"{e:+.3f}" for e in g["h4"])))
    for y in cm.TEST:
        m = d["end"] // 4 == y
        print(y, {k: round(float(np.nanmean(np.abs(pred[k][m] - d["y"][m]))), 3) for k in ("mean3/x", "mean3/u", "sarima", "no_change")})
