"""No forecast uses data dated after its fold starts, and stored predictions can be reproduced.

python checks.py, or python checks.py tabicl/x with the environment that has tabicl (two minutes; noise only)."""
import sys

import common as cm
import nets
import numpy as np
import score as sc
import tables

if __name__ == "__main__":
    d, stored = cm.load(), sc.predictions(cm.CACHE / "multi-output")
    raw = {n: np.load(cm.CACHE / f"multi-output/{f}.npz")[n.replace("/", "__")] for n, f in (("timexer/x", "nets1"), ("tsmixer/x", "nets2"))}
    for n, v in raw.items() if not sys.argv[1:] else ():
        _, _, idx, p = nets.run(n, 2019, 1)
        print(n, "largest difference with the stored run", float(np.abs(p - v[1, idx]).max()))
    # Everything dated from the fold's first quarter on is replaced by noise, except the evaluated windows.
    year, rng = 2019, np.random.default_rng(0)
    due = d["end"][:, None] + np.arange(1, cm.H + 1)
    e = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in d.items()}
    late = due >= 4 * year
    e["y"][late] = rng.normal(0, 9, late.sum())
    e["future"][late] = rng.normal(0, 9, (late.sum(), len(cm.CHANNELS)))
    after = d["end"] // 4 > year
    e["x"][after] = rng.normal(0, 9, e["x"][after].shape)
    cm.load = lambda: e
    for n in sys.argv[1:] or ("trees/x", "ridge/x"):
        _, idx, p = tables.run(n, year)
        print(n, "largest change with the future replaced by noise", float(np.abs(p - stored[n][idx]).max()))
    for n in ("timexer/x", "lstnet/m") if not sys.argv[1:] else ():
        _, _, idx, p = nets.run(n, year, 1)
        cm.load = lambda: d
        q = nets.run(n, year, 1)[3]
        cm.load = lambda: e
        print(n, "largest change with the future replaced by noise", float(np.abs(p - q).max()))
