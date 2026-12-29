"""Expectations, vacancies and institutions as further inputs of PTAH.  Rule in the task log (L326), fixed before running.

outlook.py build   writes the five series in the cache: expected growth, economic sentiment, vacancy rate, and three institutions
outlook.py read    writes outlook.json: errors of the arms X S V N Z of inputs.py against D, institutions and the usual rate, and the IMF as a rival
Sources, stored as downloaded in the cache: releases of the World Economic Outlook of the IMF (DBnomics), Eurostat, OECD, ILO and World Bank."""
import json
import sys
from pathlib import Path

import common as cm
import gdp
import numpy as np
import pandas as pd

RAW, PANEL = cm.CACHE / "economy/raw", cm.CACHE / "economy/panel.csv"
QUARTERS = range(4 * 1999, 4 * 2027)
EXPECTED, SENTIMENT, VACANCY, INSTITUTIONS = ("growth_ahead",), ("sentiment",), ("vacancies",), ("protection", "union", "self_employed")
PUBLISHED = {"04": 1, "10": 3}  # quarter of the year in which a release of the IMF is out


def releases():
    """{quarter of publication: release}"""
    return {4 * int(r[:4]) + PUBLISHED[r[5:]]: v for r, v in json.loads((RAW / "weo_vintages.json").read_text()).items()}


def ahead(origin, out, country):
    """Expected growth over the four quarters after `origin`, from the last release out by its end that covers both years."""
    y, q = divmod(origin, 4)
    for t in sorted((t for t in out if origin - 3 < t <= origin), reverse=True):
        g = out[t].get("NGDP_RPCH", {}).get(country, {})
        if str(y) in g and str(y + 1) in g:
            return ((3 - q) * g[str(y)] + (q + 1) * g[str(y + 1)]) / 4
    return np.nan


def cube(name, per):
    """{economy: {period: value}} of a Eurostat answer with one value for each economy and period."""
    j = json.loads((RAW / f"{name}.json").read_text())
    geo, time = (j["dimension"][k]["category"]["index"] for k in ("geo", "time"))
    return {c: {per(t): j["value"][str(geo[g] * len(time) + i)] for t, i in time.items() if str(geo[g] * len(time) + i) in j["value"]} for c, g in gdp.GEO.items() if g in geo}


def yearly(name, want=lambda code: True):
    out = {}
    for s in json.loads((RAW / f"{name}.json").read_text())["series"]["docs"]:
        c = next((c for c in s["series_code"].split(".") if c in cm_names()), None)
        if c and want(s["series_code"]):
            out.setdefault(c, {}).update({int(p[:4]): float(v) for p, v in zip(s["period"], s["value"]) if v not in (None, "NA")})
    return out


def cm_names():
    return set(pd.read_csv(cm.CACHE / "ilostat/panel.csv", usecols=["country"]).country)


def year_before(v, q):
    """The last yearly value known for a year before that of quarter `q`."""
    past = [y for y in v if y < q // 4]
    return v[max(past)] if past else np.nan


def build():
    import macro

    out, mood = releases(), {c: macro.quarterly(v) for c, v in cube("sentiment", macro.month).items()}
    jobs = {k: cube(k, gdp.quarter) for k in ("vacancies", "vacancies_ge10")}
    jobs = {c: max((jobs[k].get(c, {}) for k in jobs), key=len) for c in gdp.GEO}  # one coverage of firms for each economy, the longer one
    own = {}
    for r in json.loads((RAW / "self.json").read_text())[1]:
        if r["value"] is not None:
            own.setdefault(r["countryiso3code"], {})[int(r["date"])] = r["value"]
    slow = {"protection": yearly("epl", lambda k: "EPL_OV" in k and "VERSION1" in k), "union": yearly("union"), "self_employed": own}
    rows = [{"country": c, "quarter": q, "growth_ahead": ahead(q, out, c), "sentiment": mood.get(c, {}).get(q, np.nan), "vacancies": jobs.get(c, {}).get(q, np.nan)} | {k: year_before(v.get(c, {}), q) for k, v in slow.items()} for c in sorted(cm_names()) for q in QUARTERS]
    pd.DataFrame(rows).to_csv(PANEL, index=False)


def series():
    return pd.read_csv(PANEL).set_index(["country", "quarter"])


# --- readings --------------------------------------------------------------------------------------------------------------------------------------------------
def mean_of(f):
    return (f["trees"] + f["timexer"]) / 2


def arms(d, f):
    """Error of each arm, and the same less that of D, by member, period and horizon."""
    import hybrid as hy
    import inputs as ip

    year, miss, out = d["end"] // 4, {(a, m): np.abs(v - d["y"]) for a, z in f.items() for m, v in ({"mean": mean_of(z)} | {k: z[k] for k in ("trees", "timexer")}).items()}, {}
    for a in (a for a in f if a != "D"):
        for m in ("mean", "trees", "timexer"):
            for n, cut in (("path", lambda e: e.mean(1)), ("one quarter", lambda e: e[:, 0]), ("four quarters", lambda e: e[:, 3])):
                for p, ys in (ip.PERIODS | {"2023-2025": range(2023, 2026)}).items():
                    new, old = cut(miss[a, m]), cut(miss["D", m])
                    ok = np.isin(year, [*ys]) & np.isfinite(new - old)
                    out.setdefault(a, {}).setdefault(m, {}).setdefault(n, {})[p] = {"origins": int(ok.sum()), "D": float(old[ok].mean()), "arm": float(new[ok].mean())} | hy.interval(lambda w, z=(new - old)[ok]: (w @ z) / w.sum(), d["country"][ok], year[ok])
    return out


def where_known(d, f):
    """Change of the error over the path of each arm in the windows that have its own series at the origin."""
    import hybrid as hy
    import inputs as ip

    s, names, year, out = series(), np.array([str(n) for n in d["names"]]), d["end"] // 4, {}
    e = {a: np.abs(mean_of(z) - d["y"]).mean(1) for a, z in f.items()}
    for a, cols in (("X", EXPECTED), ("S", SENTIMENT), ("V", VACANCY)):
        if a in f:
            at = s[list(cols)].notna().all(axis=1).to_dict()
            known = np.array([at.get((names[c], int(q)), False) for c, q in zip(d["country"], d["end"])])
            for p, ys in ip.PERIODS.items():
                z = e[a] - e["D"]
                ok = known & np.isin(year, [*ys]) & np.isfinite(z)
                out.setdefault(a, {})[p] = {"origins": int(ok.sum()), "economies with it": len(set(d["country"][ok]))} | hy.interval(lambda w, z=z[ok]: (w @ z) / w.sum(), d["country"][ok], year[ok])
    return out


def adopted(gain):
    """Rule (a): lower error over the path in 2012-2021, with an interval below zero, and not higher in 2022-2025."""
    return {a: bool(g["mean"]["path"]["2012-2021"]["both"][1] < 0 and g["mean"]["path"]["2022-2025"]["value"] <= 0) for a, g in gain.items()}


def controls(d, f, passing):
    """Rule of L330 and L335: an arm against itself with the new series of another economy, over the path in 2012-2021; the arms without controls are left out."""
    import hybrid as hy

    year, out = d["end"] // 4, {}
    e = {a: np.abs(mean_of(z) - d["y"]).mean(1) for a, z in f.items()}
    for a in passing:
        if all(a + k in e for k in "12"):
            fake = (e[a + "1"] + e[a + "2"]) / 2
            ok = np.isin(year, [*cm.DEV]) & np.isfinite(e[a] - fake)
            i = lambda z, ok=ok: hy.interval(lambda w: (w @ z[ok]) / w.sum(), d["country"][ok], year[ok])  # noqa: E731
            out[a] = {"arm less its controls": i(e[a] - fake), "controls less D": {k: i(e[a + k] - e["D"]) for k in "12"}}
            out[a]["adopted"] = bool(out[a]["arm less its controls"]["both"][1] < 0 and all(e[a][ok].mean() < e[a + k][ok].mean() for k in "12"))
    return out


def told_apart(d, f):
    """Rule (c): slopes of the forecast on the usual rate and on the distance to it, for D and each arm, and the change of their difference."""
    import economy as ey
    import hybrid as hy

    names, year, h = np.array([str(n) for n in d["names"]]), d["end"] // 4, cm.H - 1
    a = pd.read_csv(cm.CACHE / "ilostat/panel.csv").set_index(["country", "quarter"])
    mean, now = ey.own_mean(a.une15.to_dict(), names[d["country"]], d["end"]), d["x"][:, -1, 0]
    v = {"outcome": d["y"][:, h]} | {k: mean_of(z)[:, h] for k, z in f.items()}
    ok = np.isfinite(mean) & np.all([np.isfinite(x) for x in v.values()], 0)
    g = {k: ey.two_slopes(x[ok], mean[ok], (now - mean)[ok]) for k, x in v.items()}
    apart = lambda k: lambda w: float(np.diff(g[k](w))[0])  # noqa: E731
    i = lambda q: hy.interval(q, d["country"][ok], year[ok])  # noqa: E731
    return {"cases": int(ok.sum())} | {k: {"own mean": i(lambda w, k=k: g[k](w)[0]), "distance to it": i(lambda w, k=k: g[k](w)[1]), "distance less mean": i(apart(k))} | ({} if k in ("outcome", "D") else {"distance less mean, less that of D": i(lambda w, k=k: apart(k)(w) - apart("D")(w))}) for k in v}


def yearly_change(rate, c, y):
    """Mean rate of the year less that of the year before; nan if a quarter is missing."""
    v = [rate.get((c, 4 * (y - 1) + q), np.nan) for q in range(8)]
    return np.mean(v[4:]) - np.mean(v[:4])


def imf(d, f):
    """Rule (d): the change of the mean unemployment of a year, by the April release of the IMF and by PTAH from the last quarter of the year before."""
    import hybrid as hy

    out, names, p, rows = releases(), np.array([str(n) for n in d["names"]]), mean_of(f), []
    rate = pd.read_csv(cm.CACHE / "ilostat/panel.csv").set_index(["country", "quarter"]).une15.to_dict()
    for k in np.flatnonzero((d["end"] % 4 == 3) & np.isfinite(p).all(1)):
        c, y, now = names[d["country"][k]], int(d["end"][k]) // 4 + 1, d["x"][k, -1, 0]
        g, later = (out.get(t, {}).get("LUR", {}).get(c, {}) for t in (4 * y + 1, 4 * y + 5))
        base = np.mean([rate.get((c, 4 * (y - 1) + q), np.nan) for q in range(4)])
        level = lambda r, t: r.get(str(t), np.nan)  # noqa: E731
        rows.append((d["country"][k], y, now + p[k].mean() - base, level(g, y) - level(g, y - 1), now - base, yearly_change(rate, c, y), level(later, y) - level(later, y - 1)))
    r = np.array(rows, float)
    ok, res = np.isfinite(r[:, 2:6]).all(1), {}
    for name, on, true in (("outcome of the panel", ok, 5), ("outcome of the IMF a year later", ok & np.isfinite(r[:, 6]), 6)):
        for period, ys in (("2013-2025", range(2013, 2026)), ("2013-2019", range(2013, 2020)), ("2022-2025", range(2022, 2026)), ("2023-2025", range(2023, 2026)), ("without 2020 and 2021", [y for y in range(2013, 2026) if y not in (2020, 2021)])):
            m = on & np.isin(r[:, 1], [*ys])
            e = {k: np.abs(r[m, j] - r[m, true]) for k, j in (("PTAH", 2), ("IMF", 3), ("last quarter kept", 4))}
            res.setdefault(name, {})[period] = {"cases": int(m.sum()), "economies": len(set(r[m, 0]))} | {k: float(v.mean()) for k, v in e.items()} | {"PTAH less IMF": hy.interval(lambda w, z=e["PTAH"] - e["IMF"]: (w @ z) / w.sum(), r[m, 0].astype(int), r[m, 1].astype(int)), "mean of the two": float(np.abs((r[m, 2] + r[m, 3]) / 2 - r[m, true]).mean())}
    return res


def read():
    import inputs as ip

    d = cm.load()
    f = {{"P": "D"}.get(a, a): dict(np.load(ip.FORECASTS / f"{a}.npz")) for a in ("P", *ip.WIDER) if (ip.FORECASTS / f"{a}.npz").exists()}
    s = series().reset_index()
    out = {"economies with the series": {c: int(s.dropna(subset=[c]).country.nunique()) for c in s.columns[2:]}, "arms": arms(d, f), "windows with the series": where_known(d, f)}
    more = {a + k: dict(np.load(p)) for a in "XSVNZ" for k in "12" if (p := ip.FORECASTS / f"{a + k}.npz").exists()}
    out |= {"adopted by the rule": adopted(out["arms"]), "controls": controls(d, f | more, "XSVNZ"), "structural and cyclical": told_apart(d, f), "IMF": imf(d, np.load(ip.FORECASTS / "D.npz"))}  # the arms are measured against P, the 20 series, called D here as in L326; the IMF against the main model
    (Path(__file__).resolve().parent / "outlook.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    build() if sys.argv[1] == "build" else read()
