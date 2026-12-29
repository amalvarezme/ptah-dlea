"""GDP and consumer price growth in the forecasters of the sister repository.  Rule in the task log (L286).

The pattern is that of its `gdp_input.channel`: while `channel` is active the frozen pipeline reads two more series, after the frozen ones and before
the three regime flags, and the Shapley groups gain "output and prices".  Nothing of that repository is written.  SARIMA, persistence and the seasonal
naive read only the rate and keep their forecasts of the first version.

The new stores go to `CACHE`; `FIRST` holds those of the first version and is only read.  SISTER_CACHE moves the output of a trial elsewhere."""
import contextlib
import csv
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[5]
SISTER = Path(os.environ.get("SISTER", ROOT.parent / "hamiltonianEconomia"))
FIRST = ROOT / ".papersmith/cache/oe1-r05"
CACHE = Path(os.environ.get("SISTER_CACHE", ROOT / ".papersmith/cache/oe1-r07"))
PANEL, OUTLOOK = (ROOT / ".papersmith/cache/oe1-r07" / f for f in ("ilostat/panel.csv", "economy/panel.csv"))
MACRO, GROUP, LAGS = ("gdp", "cpi"), "output and prices", 4
FURTHER = {"growth_ahead": GROUP, "sentiment": GROUP, "vacancies": "labour-market flows", "protection": "education composition", "union": "education composition", "self_employed": "education composition"}  # L347
ADDED = (*MACRO, *FURTHER)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"  # for the processes started from here


def series(path=None, further=None):
    """{series: {(economy, quarter): value}} of our panels, the two growths and the six further series; a missing value has no entry."""
    out = {}
    for file, names in ((path or PANEL, MACRO), (further or OUTLOOK, tuple(FURTHER))):
        with open(file) as f:
            rows = list(csv.DictReader(f))
        out |= {n: {(r["country"], int(float(r["quarter"]))): float(r[n]) for r in rows if r[n] not in ("", "nan")} for n in names}
    return out


def augment(panel, s):
    """A copy of the sister panel whose quarter carries the added series of that quarter (nan where unknown)."""
    return {k: dict(row, **{n: s[n].get(k, np.nan) for n in s}) for k, row in panel.items()}


def unsurveyed(d, panel, s, g):
    """The added series, from column g, in the quarters without a labor force survey.  The panel has no row for them, so its windows would miss
    what is known there and our forecaster reads.  The labor series and the flags of those quarters stay missing."""
    n = d["x"].shape[1]
    for i, (c, o) in enumerate(d["keys"]):
        for t, q in enumerate(range(o - n + 1, o + 1)):
            if (c, q) not in panel:
                d["x"][i, t, g:g + len(s)] = [v.get((c, q), np.nan) for v in s.values()]
    return d


@contextlib.contextmanager
def channel(ns, s):
    """`mixed.load` adds the series to every row, `mixed.samples` appends them to the full feature list, and each joins its group: "output and
    prices", new and last, so that the earlier groups keep their place, or one of those.  With `s` None nothing changes."""
    if s is None:
        yield
        return
    m, ph, names = ns.m, ns.ph, tuple(s)
    saved = m.load, m.samples, ph.FEATURES, ph.GROUPS, ph.NAMES
    load, samples, full = m.load, m.samples, m.RATES + m.STRUCTURE + m.FLOWS
    m.load = lambda: augment(load(), s)
    m.samples = lambda panel, features: unsurveyed(samples(panel, features + names), panel, s, len(full)) if features == full else samples(panel, features)
    ph.FEATURES = full + names
    groups = dict(saved[3])
    for n in names:
        g = FURTHER.get(n, GROUP)
        assert g == GROUP or g in saved[3], g
        groups[g] = (*groups.get(g, ()), n)
    ph.GROUPS = groups
    ph.NAMES = list(ph.GROUPS)
    try:
        yield
    finally:
        m.load, m.samples, ph.FEATURES, ph.GROUPS, ph.NAMES = saved


def local_linear(m, d, tr, ev):
    """`mixed.local_linear` plus the two standardized series over the same four lags; missing values enter as 0."""
    g = len(m.RATES + m.STRUCTURE + m.FLOWS)
    out = np.full((len(ev), len(m.H)), np.nan)
    for c in set(d["country"][ev]):
        own, rows = tr[d["country"][tr] == c], ev[d["country"][ev] == c]
        if len(own) < 12:
            continue
        stats = m.fit_stats(d, own)

        def F(idx):
            z = m.design(d, idx, stats)[0]
            return np.concatenate([np.ones((len(idx), 1)), z[:, -LAGS:, 0], d["season"][idx][:, 1:], z[:, -LAGS:, g], z[:, -LAGS:, g + 1]], 1)
        A = F(own)
        W = np.full((A.shape[1], len(m.H)), np.nan)
        for j in range(len(m.H)):
            ok = ~np.isnan(d["y"][own, j])
            if ok.sum() < 8:
                continue
            pen = np.sqrt(1e-2 * ok.sum()) * np.diag(np.r_[0, np.ones(A.shape[1] - 1)])
            W[:, j] = np.linalg.lstsq(np.vstack([A[ok], pen]), np.r_[d["y"][own][ok, j], np.zeros(len(pen))], rcond=None)[0]
        out[np.searchsorted(ev, rows)] = F(rows) @ W
    return out


# ---------------------------------------------------------------- the sister pipeline

def modules(root, year):
    """The frozen pipeline with the target cutoff of fold `year`, and the modules of the sister package that the refits use."""
    root, sys.dont_write_bytecode = Path(root), True
    for p in (root / "implementations/unemployment-forecast/src", root / "datasets/path-pilot"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from Unemployment_Forecast import combined as C
    from Unemployment_Forecast import families as F
    from Unemployment_Forecast import heldout as H

    ns = H.pipeline(F.cutoff_of(year))
    ns.torch.set_num_threads(1)
    return ns, C, F, H


@contextlib.contextmanager
def fold(root, year, on=True):
    """Samples, panel and folds of a year by the code that ran it in the first version, with the two series unless `on` is False."""
    ns, C, F, H = modules(root, year)
    pilot = None
    if year < 2023:  # the development folds were run by the pilot's file: the same function, but its rounding moves the epoch chosen in some fits
        import pilot
    with channel(ns, series() if on else None):
        d, panel = ns.sz.prepare(), ns.m.load()
        s = C.setup(ns, d, year) if pilot is None else pilot.setup(d, year)
        yield SimpleNamespace(ns=ns, C=C, F=F, H=H, pilot=pilot, d=d, panel=panel, s=s)


def save(path, **arrays):
    """Whole or not at all, and never into the first version."""
    path = Path(path)
    assert FIRST.resolve() not in path.resolve().parents, f"{path} belongs to the first version"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{os.getpid()}-{path.name}")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def parallel(jobs):
    """Calls (function, arguments...) in JOBS processes of one thread each; one after another with JOBS unset."""
    n = int(os.environ.get("JOBS", 1))
    if n == 1:
        return [f(*a) for f, *a in jobs]
    from joblib import Parallel, delayed

    return Parallel(n)(delayed(f)(*a) for f, *a in jobs)
