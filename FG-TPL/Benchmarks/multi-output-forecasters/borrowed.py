"""Which differences between PSANH and PTAH, SARIMA aside, would make PTAH more accurate?  Rule in the task log (L223), fixed before running.

borrowed.py run NAME...   forecasts of both members with each change, in the cache (B0 is PTAH unchanged)
borrowed.py read          writes borrowed.json"""
import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import common as cm
import gate as g
import inputs as ip
import nets
import numpy as np
import tables
import uncertainty as un
import weights as wt

STORE, YEARS = cm.CACHE / "multi-output-borrowed", g.YEARS
PANDEMIC = (4 * 2020 + 1, 4 * 2021)  # 2020Q2 to 2021Q1
NAMES = {"B1": "Weight of the pandemic quarters", "B2": "Seasonal shift from the data", "B3": "Linear part of the whole window", "B4": "Linear part and seasonal shift", "B5": "Seasonal-naive scale",
         "B6": "Cost of PSANH", "B7": "Economy in the trees", "B8": "No series hidden", "B9": "The changes that help, together"}
CHANGES = {"B0": {}, "B1": {"pandemic": True}, "B2": {"season": True}, "B3": {"linear": True}, "B4": {"linear": True, "season": True}, "B5": {"scale": "naive"},
           "B6": {"pandemic": True, "scale": "naive", "squared": True}, "B7": {"economy": True}, "B8": {"hide": 0.}}


# ---------------------------------------------------------------- the pieces of PSANH

def naive_error(d):
    """Error of the change seen from the same quarter one year before [origins, horizons]."""
    x = d["x"][:, :, 0]
    return d["y"] - np.column_stack([x[:, cm.L - 5 + h] - x[:, -1] for h in range(1, cm.H + 1)])


def scale(d, idx, y, kind):
    if kind != "naive":
        return cm.scales(d, idx, y)
    e, c = np.where(np.isnan(y[idx]), np.nan, naive_error(d)[idx]), d["country"][idx]
    s = np.array([np.sqrt(np.nanmean(e[c == k] ** 2)) if np.isfinite(e[c == k]).any() else np.nan for k in range(len(d["names"]))])
    return np.where(np.isnan(s), np.nanmedian(s), np.clip(s, .1, None))


def pandemic(d, idx, y):
    """Weight of each training cell: one, and for the flagged quarters the inverse ratio of their squared scaled seasonal-naive errors to those of the rest."""
    due = d["end"][idx][:, None] + np.arange(1, cm.H + 1)
    e = np.where(np.isnan(y[idx]), np.nan, naive_error(d)[idx]) / scale(d, idx, y, "naive")[d["country"][idx]][:, None]
    on = (due >= PANDEMIC[0]) & (due <= PANDEMIC[1])
    if not np.isfinite(e[on]).any():
        return np.ones(on.shape)
    return np.where(on, np.nanmean(e[~on] ** 2) / np.nanmean(e[on] ** 2), 1.)


def shift(d, idx, one):
    """Seasonal shift [all origins, horizons] from the one-quarter changes `one` of the training origins `idx`."""
    c, q = d["country"][idx], (d["end"][idx] + 1) % 4
    change = np.array([[np.nanmean(v) if np.isfinite(v := one[(c == k) & (q == t)]).sum() >= 2 else 0. for t in range(4)] for k in range(len(d["names"]))])
    level = np.cumsum(change - change.mean(1, keepdims=True), 1)
    of = lambda t: level[d["country"], t % 4]  # noqa: E731
    return np.column_stack([of(d["end"] + h) - of(d["end"]) for h in range(1, cm.H + 1)])


def linear(d, part, s, penalty):
    """Ridge on the window of all the series, its marks, the quarter, the region and the economy: forecasts [all origins, horizons]."""
    idx, y = part
    every = np.arange(len(d["end"]))
    stats = cm.windows(d, idx)[3]
    x = lambda i: np.column_stack([np.nan_to_num(cm.tabular(d, i, stats, True)[0]), cm.windows(d, i, stats)[1][:, :-1].reshape(len(i), -1), np.eye(len(d["names"]))[d["country"][i]]])  # noqa: E731
    a, b, t, out = x(idx), x(every), y[idx] / s[d["country"][idx]][:, None], []
    m, sd = a.mean(0), a.std(0)
    sd = np.where(sd < 1e-6, np.inf, sd)
    a, b = (a - m) / sd, (b - m) / sd
    for h in range(cm.H):
        ok = np.isfinite(t[:, h])
        u, w = a[ok], np.clip(t[ok, h], -4, 4)
        c = u.mean(0)
        out.append((b - c) @ np.linalg.solve((u - c).T @ (u - c) + penalty * np.eye(u.shape[1]), (u - c).T @ (w - w.mean())) + w.mean())
    return np.column_stack(out) * s[d["country"]][:, None]


def base(d, part, s, change, penalty):
    """What both members add to [all origins, horizons], from the training part only."""
    out = linear(d, part, s, penalty) if change.get("linear") else np.zeros(d["y"].shape)
    if change.get("season"):
        idx, y = part
        out = out + shift(d, idx, (y - out)[idx, 0])
    return out


# ---------------------------------------------------------------- the two members

def trees(d, part, idx, s, off, cell, change):
    from sklearn.ensemble import HistGradientBoostingRegressor

    tr, y = part
    a, stats = tables.features(d, tr, None, True, s)
    b = tables.features(d, idx, stats, True, s)[0]
    if change.get("economy"):
        a, b = np.column_stack([a, d["country"][tr]]), np.column_stack([b, d["country"][idx]])
    t, out = (y - off)[tr] / s[d["country"][tr]][:, None], []
    for h in range(cm.H):
        ok = np.isfinite(t[:, h])
        fit = HistGradientBoostingRegressor(loss="squared_error" if change.get("squared") else "absolute_error", max_iter=200, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=20, l2_regularization=1, random_state=0,
                                            categorical_features=[a.shape[1] - 1] if change.get("economy") else None)
        out.append(fit.fit(a[ok], t[ok, h], sample_weight=cell[ok, h] if change.get("pandemic") else None).predict(b))
    return np.column_stack(out) * s[d["country"][idx]][:, None] + off[idx]


def net(d, seed, tr, va, epochs, s, off, cell, change, at=None):
    """The transformer, trained as nets.train does; returns the chosen epochs, or its forecasts at `at`."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    idx, y = tr
    hide = change.get("hide", nets.HIDE)
    x, stats = nets.tensors(d, idx, None, True)
    f = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    t, c = f((y - off)[idx] / s[d["country"][idx]][:, None]), f(cell)
    m = nets.Net("timexer", x[0].shape[2], len(d["names"]), len(d["regions"]), 1)
    opt = torch.optim.AdamW(m.parameters(), lr=.004, weight_decay=.03)
    ok, best, chosen = ~torch.isnan(t), np.inf, epochs
    if va is not None:
        xv, tv = nets.tensors(d, va[0], stats, True)[0], f((va[1] - off)[va[0]] / s[d["country"][va[0]]][:, None])
        okv = ~torch.isnan(tv)
    cost = (lambda a, b: (a - b) ** 2) if change.get("squared") else (lambda a, b: nn.functional.smooth_l1_loss(a, b, reduction="none", beta=.5))
    for ep in range(1, epochs + 1):
        m.train()
        for b in torch.randperm(len(idx)).split(256):
            xb = [a[b] for a in x]
            keep = (torch.rand(len(b), 1, xb[0].shape[2]) > hide).float()
            xb[0], xb[1], xb[2] = xb[0] * keep, xb[1] * keep, xb[2] * keep[:, 0]
            e = cost(m(*xb)[:, 0], torch.nan_to_num(t[b])) * ok[b] * c[b]
            loss = e.sum() / (ok[b] * c[b]).sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.)
            opt.step()
        if va is not None and ep % 3 == 0:
            m.eval()
            with torch.no_grad():
                v = (m(*xv)[:, 0] - tv)[okv].abs().mean().item()
            if v < best:
                best, chosen = v, ep
    if at is None:
        return chosen
    m.eval()
    with torch.no_grad():
        out = m(*nets.tensors(d, at, stats, True)[0])[:, 0].numpy()
    return out * s[d["country"][at]][:, None] + off[at]


def job(change, year, seed):
    import torch

    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    d = ip.data("D")
    p, idx, penalty = cm.fold(d, year), un.served(d, year), None
    inner = scale(d, *p["inner"], change.get("scale"))
    if change.get("linear"):
        va, yv = p["valid"]
        penalty = min((*tables.PENALTIES, 1e5), key=lambda q: np.nanmean(np.abs(linear(d, p["inner"], inner, q) - yv)[va]))
    s, cell = scale(d, *p["train"], change.get("scale")), lambda part: pandemic(d, *part) if change.get("pandemic") else np.ones((len(part[0]), cm.H))  # noqa: E731
    off = base(d, p["train"], s, change, penalty)
    if seed is None:
        return idx, trees(d, p["train"], idx, s, off, cell(p["train"]), change), penalty
    epochs = net(d, seed, p["inner"], p["valid"], nets.EPOCHS, inner, base(d, p["inner"], inner, change, penalty), cell(p["inner"]), change)
    return idx, net(d, seed, p["train"], None, epochs, s, off, cell(p["train"]), change, idx), penalty


def run(names, changes=CHANGES):
    from joblib import Parallel, delayed

    STORE.mkdir(exist_ok=True)
    jobs = [(n, y, s) for n in names for y in YEARS[::-1] for s in (*nets.SEEDS, None)]
    out = {(n, s): np.full(ip.data("D")["y"].shape, np.nan) for n in names for s in (*nets.SEEDS, None)}
    for (n, y, s), (idx, v, penalty) in zip(jobs, Parallel(18)(delayed(job)(changes[n], y, s) for n, y, s in jobs)):
        out[n, s][idx] = v
        if s is None and penalty:
            print(n, y, "penalty", penalty)
    for n in names:
        np.savez(STORE / f"{n}.npz", trees=out[n, None], timexer=np.mean([out[n, s] for s in nets.SEEDS], 0))


# ---------------------------------------------------------------- reading

def together(chosen):
    """The union of the changes that help, by L223."""
    out = {}
    for n in chosen:
        out |= CHANGES[n]
    return out


def helpful(res):
    """Names of the changes for B9: lower error on all the cells of the choice and without 2020 and 2021, one of each family."""
    gain = lambda n, c: res[c][n]["minus PTAH"]["all"]["value"]  # noqa: E731
    good = [n for n in CHANGES if n != "B0" and gain(n, "choice") < 0 and gain(n, "choice without 2020 and 2021") < 0]
    for family in (("B2", "B3", "B4"), ("B1", "B5", "B6")):
        some = sorted((n for n in good if n in family), key=lambda n: gain(n, "choice"))
        good = [n for n in good if n not in some[1:]]
    return good


def read():
    p, q = g.panel(), un.sister()
    at = g.cells(p, q)
    names = [n for n in NAMES if (STORE / f"{n}.npz").exists()]
    member = {n: {k: np.load(STORE / f"{n}.npz")[k][p["keep"]] for k in ("trees", "timexer")} for n in ("B0", *names)}
    f = {n: (v["trees"] + v["timexer"]) / 2 for n, v in member.items()}
    stored = p["f"][:, :2]
    run_ = at["choice"] | at["held out"]
    out = {"names": NAMES, "largest distance of B0 to the stored forecasts": {k: float(np.abs(member["B0"][k] - stored[:, j])[run_].max()) for j, k in enumerate(("trees", "timexer"))}}
    err = {n: np.abs(v - p["y"]) for n, v in f.items()}
    diff = np.stack([err[n] - err["B0"] for n in names], 2)
    due = p["end"][:, None] + np.arange(1, cm.H + 1)
    at["2020 and 2021"] = at["choice"] & np.isin(due // 4, (2020, 2021))
    psanh, of = np.full(p["y"].shape, np.nan), {n: i for i, n in enumerate(p["key"])}
    for n, v, last in zip(q["key"], q["point"], q["last"]):
        if n in of:
            psanh[of[n]] = np.abs(v - last - p["y"][of[n]])
    for c, on in at.items():
        full, first = on.all(1), on[:, 0]
        i, h = np.nonzero(on)
        views = {"all": (diff[i, h], p["country"][i], due[i, h]), "one quarter": (diff[first, 0], p["country"][first], due[first, 0]), "path": (diff[full].mean(1), p["country"][full], due[full, 0])}
        got = {v: wt.together(*a) for v, a in views.items()}
        e = lambda z: {"all": float(z[on].mean()), "one quarter": float(z[first, 0].mean()), "path": float(z[full].mean()), "by horizon": [float(z[on[:, j], j].mean()) for j in range(cm.H)]}  # noqa: E731
        side = lambda n: {k: float(np.abs(v - p["y"])[on].mean()) for k, v in member[n].items()}  # noqa: E731
        out[c] = {"cells": int(on.sum()), "PSANH": e(psanh), "B0": e(err["B0"]) | side("B0"), **{n: e(err[n]) | side(n) | {"minus PTAH": {v: got[v][j] for v in got}} for j, n in enumerate(names)}}
    return out


def show(out):
    r3 = lambda v: np.round(v, 3).tolist()  # noqa: E731
    print(out["largest distance of B0 to the stored forecasts"])
    for c in ("choice", "choice without 2020 and 2021", "2020 and 2021", "held out"):
        o = out[c]
        print(f"\n{c} {o['cells']}  PSANH {r3(list(o['PSANH'].values())[:3])}  PTAH {r3(list(o['B0'].values())[:3])} trees {o['B0']['trees']:.3f} transformer {o['B0']['timexer']:.3f}")
        for n in NAMES:
            if n in o:
                v, m = o[n], o[n]["minus PTAH"]
                print(f"{n} {NAMES[n]:34s} {v['all']:.3f} {v['one quarter']:.3f} {v['path']:.3f} trees {v['trees']:.3f} transf {v['timexer']:.3f} | all {m['all']['value']:+.3f} {r3(m['all']['plain'])} together {r3(m['all']['together'])} | one {m['one quarter']['value']:+.3f} {r3(m['one quarter']['plain'])} | path {m['path']['value']:+.3f} {r3(m['path']['plain'])}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2:] or list(CHANGES))
    else:
        out = read()
        if "B9" not in out["choice"]:
            good = helpful(out)
            print("B9 joins", good, together(good))
            if len(good) > 1:
                run(["B9"], {"B9": together(good)})
                out = read()
            out["B9 joins"] = good
        (Path(__file__).resolve().parent / "borrowed.json").write_text(json.dumps(out, indent=1) + "\n")
        show(out)
