"""What each forecaster offers side by side: error with one output and with four, size, way of reaching four quarters, and stability of its reasons.

balance.py   main environment; reads modern.json, sizes.json and full.json, computes the stable share of PTAH on the cases that the explained forecasters share and its difference from theirs, and writes balance.json.  Rules in the task log (L275, L316)."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUTS = {"PTAH": "mixed", "PSANH": "mixed", "TabICLv2": "separate", "Chronos-2": "joint", "TSMixer": "joint", "Pooled LSTNet": "joint", "Gradient boosting": "separate", "Pooled ridge": "separate", "Local linear": "separate", "SARIMA": "chained"}
EXPLAINED = {"PSANH": "PSANH", "SARIMA": "SARIMA", "Pooled LSTNet": "LSTNet", "Pooled ridge": "ridge"}


def frontier(points):
    """Names that no other point improves in one quantity without losing in the other; `points` {name: (a, b)}, both better when lower."""
    return [k for k, p in points.items() if not any(all(x <= y for x, y in zip(q, p)) and q != p for q in points.values())]


def kept(q):
    """Last-year reasons of the mean forecast four quarters ahead: which exist and which keep their sign in every other filling [cases, inputs]."""
    import full as fu
    import wide as wd

    at = lambda v: v[:, :, fu.LAST, fu.H4]  # noqa: E731
    v = at(q["stored"])
    return v != 0, np.all([np.isnan(at(o)) | (np.sign(at(o)) == np.sign(v)) for o in wd.others(q)], 0)


def advantage(a, b, country, year):
    """Stable share of `a` less that of `b`, each a pair of kept(), economies and years resampled together (L316)."""
    import hybrid as hy

    share = lambda w, q: (w[:, None] * (q[0] & q[1])).sum() / (w[:, None] * q[0]).sum()  # noqa: E731
    return hy.interval(lambda w: share(w, a) - share(w, b), country, year)


def ptah():
    """On the shared cases: their number, the stable share of the last-year reasons of the mean of the two members, and that share less the one of each other forecaster, over all the inputs of each and over those that both read."""
    import adopted as ad
    import full as fu
    import inputs as ip
    import others as ot
    import wide as wd

    d, p = ip.data("D"), wd.load("D")
    on = np.array(sorted(set(ot.load()["SARIMA"]["idx"]) & set(p["idx"])))
    q = ad.pick({"idx": p["idx"], "trees": p["trees"], "timexer": p["timexer"]}, on)
    mean = {k: (v + q["timexer"][k]) / 2 for k, v in q["trees"].items() if k in q["timexer"] and np.ndim(v) == 4}
    co, year, own = d["country"][on], d["end"][on] // 4, kept(mean)
    theirs = {"PSANH": ad.load()} | ot.load()
    less = {}
    for name, who in {v: k for k, v in EXPLAINED.items()}.items():
        b = kept(ad.pick({"idx": theirs[name]["idx"], "mean": theirs[name]["mean"]}, on)["mean"])
        read = b[0].any(0)
        less[who] = {"all inputs": advantage(own, b, co, year), "inputs that both read": advantage([x[:, read] for x in own], [x[:, read] for x in b], co, year), "inputs of the other": int(read.sum())}
    return len(on), fu.trust(mean, co, year)["stable, share of the reasons"], less


def main():
    read = lambda n: json.loads((HERE / n).read_text())  # noqa: E731
    modern, sizes, full = read("modern.json"), read("sizes.json"), read("full.json")
    cases, own, less = ptah()
    stable = {"PTAH": own} | {k: full["explanations of the others"][v]["stable, share of the reasons"] for k, v in EXPLAINED.items()}
    one, path = (modern["held out"][k]["mae"] for k in ("one quarter", "path"))
    rows = {k: {"parameters": sizes[k]["parameters"], "one quarter": one[k], "path": path[k], "by horizon": modern["by horizon"][k], "growth": modern["by horizon"][k][3] - modern["by horizon"][k][0], "outputs": how} | ({"stable": stable[k]} if k in stable else {}) for k, how in OUTPUTS.items()}
    size = lambda v: frontier({k: (r["parameters"], r[v]) for k, r in rows.items()})  # noqa: E731
    out = {"shared cases": cases, "forecasters": rows, "stable reasons, PTAH less the other": less, "frontier": {"size and one quarter": size("one quarter"), "size and path": size("path"), "path and stable reasons": frontier({k: (r["path"], -r["stable"]["value"]) for k, r in rows.items() if "stable" in r})}}
    (HERE / "balance.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["frontier"]), cases, own)


if __name__ == "__main__":
    main()
