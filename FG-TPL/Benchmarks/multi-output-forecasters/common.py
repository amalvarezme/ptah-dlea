"""Samples, folds and features shared by every multi-output forecaster of this comparison.

A sample is an economy at a quarter: eight quarters of eight labour series (six groups of inputs) and, as target, the change of the
unemployment rate from that quarter to each of the next four.  A fold is the four origins of one year; training uses only targets dated
before that year.  Epochs and penalties are chosen with the same cut one year earlier: fitted on targets dated before the year before and
validated on the origins whose first target falls in it, so nothing is fitted on a date later than an origin it serves."""
from pathlib import Path

import numpy as np
import pandas as pd

CACHE = Path(__file__).resolve().parents[5] / ".papersmith/cache/oe1-r07"  # oe1-r06 holds the runs with 20 series, oe1-r05 those without GDP and prices
GROUPS = {"total": ["une15"], "youth": ["une1524"], "education": ["une_bas", "une_int", "une_adv"], "participation": ["part15"], "employment": ["emp15"], "long_term": ["ltu12"]}
CHANNELS = [c for v in GROUPS.values() for c in v]
L, H, DEV, TEST = 8, 4, range(2012, 2022), range(2022, 2026)


def load():
    df = pd.read_csv(CACHE / "ilostat/panel.csv")
    names, out = sorted(df.country.unique()), {k: [] for k in ("x", "brk", "y", "country", "group", "end", "future")}
    for c, g in df.groupby("country"):
        g = g.set_index("quarter").sort_index()
        v, brk = g[CHANNELS].reindex(range(g.index.min() - L, g.index.max() + H + 1)), g.brk.reindex(range(g.index.min() - L, g.index.max() + H + 1)).fillna(0) > 0
        for e in g.index:
            w = v.loc[e - L + 1:e].values
            if np.isnan(w[-1, 0]) or np.isnan(w[:, 0]).sum() > 3:
                continue
            f = v.loc[e + 1:e + H].values - w[-1]
            f[np.cumsum(brk.loc[e + 1:e + H].values) > 0] = np.nan
            if np.isnan(f[:, 0]).all() and e // 4 < TEST[-1]:
                continue
            for k, a in zip(out, (w, brk.loc[e - L + 1:e].values, f[:, 0], names.index(c), g.group.iloc[0], e, f)):
                out[k].append(a)
    d = {k: np.array(a) for k, a in out.items()}
    d["names"], d["regions"] = names, sorted(set(d["group"]))
    d["region"] = np.array([d["regions"].index(g) for g in d["group"]])
    return d


def fold(d, year):
    """Indices and masked targets: training, inner training, inner validation and evaluation."""
    due = d["end"][:, None] + np.arange(1, H + 1)
    cut = lambda lo, hi: np.where((due >= lo) & (due < hi), d["y"], np.nan)
    q = 4 * year
    issued = (due[:, :1] >= q - 4) & (due[:, :1] < q)
    parts = {"train": cut(0, q), "inner": cut(0, q - 4), "valid": np.where(issued, cut(q - 4, q), np.nan)}
    parts = {k: (np.flatnonzero(~np.isnan(v).all(1)), v) for k, v in parts.items()}
    parts["test"] = (np.flatnonzero(d["end"] // 4 == year), d["y"])
    return parts


def windows(d, idx, stats=None):
    """Changes to the last observed value, scaled, their masks, and the last levels, scaled."""
    x = d["x"][idx].copy()
    last = np.full((len(x), x.shape[2]), np.nan)
    for t in range(L):
        last = np.where(np.isnan(x[:, t]), last, x[:, t])
    dyn = x - last[:, None]
    if stats is None:
        stats = np.nanstd(dyn, (0, 1)) + 1e-6, np.nanmean(last, 0), np.nanstd(last, 0) + 1e-6
    z, level = np.clip(dyn / stats[0], -6, 6), (last - stats[1]) / stats[2]
    return np.nan_to_num(z), (~np.isnan(x)).astype(float), np.nan_to_num(np.clip(level, -4, 4)), stats


def tabular(d, idx, stats, extra):
    z, m, level, stats = windows(d, idx, stats)
    k = slice(None) if extra else slice(0, 1)
    z = np.where(m > 0, z, np.nan)
    return np.column_stack([z[:, :-1, k].reshape(len(idx), -1), level[:, k], np.eye(4)[d["end"][idx] % 4], np.eye(len(d["regions"]))[d["region"][idx]], d["brk"][idx].any(1)]), stats


def scales(d, idx, y):
    """Typical size of the four-quarter change of each economy in the training targets, to weigh the loss."""
    s = np.array([np.sqrt(np.nanmean(y[idx][d["country"][idx] == c] ** 2)) if (d["country"][idx] == c).any() else np.nan for c in range(len(d["names"]))])
    return np.where(np.isnan(s), np.nanmedian(s), np.clip(s, .2, None))
