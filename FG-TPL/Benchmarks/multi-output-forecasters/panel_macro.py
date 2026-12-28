"""Writes the panel with two more columns, four-quarter growth of real GDP and of consumer prices, in the cache of the runs with both.

The labour columns are copied as they are.  Quarters that only have the new series are added as rows without labour data, so that a window
that starts before the first labour quarter still finds them; such a row is never an origin, because an origin needs the rate."""
import common as cm
import macro
import numpy as np
import pandas as pd

OLD, OUT = cm.CACHE.parent / "oe1-r05/ilostat/panel.csv", cm.CACHE / "ilostat/panel.csv"


def build():
    df = pd.read_csv(OLD)
    new, parts = {"gdp": macro.output(), "cpi": macro.prices()}, []
    for c, g in df.groupby("country", sort=False):
        lo, hi = g.quarter.min() - cm.L + 1, g.quarter.max()
        g = g.set_index("quarter").reindex(range(lo, hi + 1))
        known = g.country.notna()
        for k, s in new.items():
            g[k] = [s[c].get(q, np.nan) for q in g.index]
        g = g[known | g[["gdp", "cpi"]].notna().any(axis=1)]
        g["country"], g["group"] = c, g.group.dropna().iloc[0]
        parts.append(g.reset_index())
    return pd.concat(parts, ignore_index=True)[[*df.columns, *new]]


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    build().to_csv(OUT, index=False)
    print(OUT, pd.read_csv(OUT).shape)
