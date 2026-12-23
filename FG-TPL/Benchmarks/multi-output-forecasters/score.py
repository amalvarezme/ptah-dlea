"""Errors of every forecaster on common cells.  python score.py dev|test [MODEL...]   Read "test" only for models chosen on "dev"."""
import sys

import common as cm
import numpy as np


def predictions(folder):
    out = {}
    for f in sorted(folder.glob("*.npz")):
        for k, v in np.load(f).items():
            out[k.replace("__", "/")] = np.nanmean(v, 0) if len(v) > 1 else v[0]
    return out


def by_economy(e, co):
    """Mean error of each economy, by horizon and over the path."""
    m = np.array([np.nanmean(e[co == c], 0) for c in np.unique(co)])
    return np.column_stack([m, m.mean(1)])


def interval(a, draws=4000):
    i = np.random.default_rng(0).integers(len(a), size=(draws, len(a)))
    return [float(np.nanmean(a)), *np.nanquantile(np.nanmean(a[i], 1), (.025, .975)).tolist()]


def table(pred, d, years, names=None):
    m = np.isin(d["end"] // 4, [*years])
    names = names or list(pred)
    ok = np.logical_and.reduce([np.isfinite(pred[n][m]) for n in names]) & np.isfinite(d["y"][m])
    err = {n: by_economy(np.where(ok, np.abs(pred[n][m] - d["y"][m]), np.nan), d["country"][m]) for n in names}
    out = {n: {"mae": np.nanmean(e, 0).tolist()} for n, e in err.items()}
    for n in names:
        if n[-2:] in ("/x", "/m") and n[:-2] + "/u" in err:
            out[n]["minus_rate_only"] = {h: interval(err[n][:, j] - err[n[:-2] + "/u"][:, j]) for h, j in (("h1", 0), ("h4", 3), ("path", 4))}
    return out, err, int(ok.any(1).sum())


if __name__ == "__main__":
    d, pred = cm.load(), predictions(cm.CACHE / "multi-output")
    part, names = sys.argv[1], sys.argv[2:] or None
    out, _, n = table(pred, d, cm.DEV if part == "dev" else cm.TEST, names)
    print(part, n, "origins")
    for k, v in sorted(out.items(), key=lambda q: q[1]["mae"][-1]):
        g = v.get("minus_rate_only")
        print(f"{k:18}" + " ".join(f"{e:.3f}" for e in v["mae"]) + ("   path vs rate only " + " ".join(f"{e:+.3f}" for e in g["path"]) + "   h1 " + " ".join(f"{e:+.3f}" for e in g["h1"]) if g else ""))
