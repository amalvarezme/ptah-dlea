"""What each forecaster offers side by side: error with one output and with four, size, way of reaching four quarters, and stability of its reasons.

balance.py   main environment; reads modern.json, sizes.json and full.json, computes the stable share of PTAH on the cases that the explained forecasters share, and writes balance.json.  Rule in the task log (L275)."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUTS = {"PTAH": "mixed", "PSANH": "mixed", "TabICLv2": "separate", "Chronos-2": "joint", "TSMixer": "joint", "Pooled LSTNet": "joint", "Gradient boosting": "separate", "Pooled ridge": "separate", "Local linear": "separate", "SARIMA": "chained"}
EXPLAINED = {"PSANH": "PSANH", "SARIMA": "SARIMA", "Pooled LSTNet": "LSTNet", "Pooled ridge": "ridge"}


def frontier(points):
    """Names that no other point improves in one quantity without losing in the other; `points` {name: (a, b)}, both better when lower."""
    return [k for k, p in points.items() if not any(all(x <= y for x, y in zip(q, p)) and q != p for q in points.values())]


def ptah():
    """Stable share of the last-year reasons of the mean of the two members on the shared cases, and size of the parts over net change."""
    import adopted as ad
    import full as fu
    import inputs as ip
    import others as ot
    import wide as wd

    d, p = ip.data("D"), wd.load("D")
    on = np.array(sorted(set(ot.load()["SARIMA"]["idx"]) & set(p["idx"])))
    q = ad.pick({"idx": p["idx"], "trees": p["trees"], "timexer": p["timexer"]}, on)
    mean = {k: (v + q["timexer"][k]) / 2 for k, v in q["trees"].items() if k in q["timexer"] and np.ndim(v) == 4}
    return len(on), fu.trust(mean, d["country"][on], d["end"][on] // 4)["stable, share of the reasons"]


def main():
    read = lambda n: json.loads((HERE / n).read_text())  # noqa: E731
    modern, sizes, full = read("modern.json"), read("sizes.json"), read("full.json")
    cases, own = ptah()
    stable = {"PTAH": own} | {k: full["explanations of the others"][v]["stable, share of the reasons"] for k, v in EXPLAINED.items()}
    one, path = (modern["held out"][k]["mae"] for k in ("one quarter", "path"))
    rows = {k: {"parameters": sizes[k]["parameters"], "one quarter": one[k], "path": path[k], "by horizon": modern["by horizon"][k], "growth": modern["by horizon"][k][3] - modern["by horizon"][k][0], "outputs": how} | ({"stable": stable[k]} if k in stable else {}) for k, how in OUTPUTS.items()}
    size = lambda v: frontier({k: (r["parameters"], r[v]) for k, r in rows.items()})  # noqa: E731
    out = {"shared cases": cases, "forecasters": rows, "frontier": {"size and one quarter": size("one quarter"), "size and path": size("path"), "path and stable reasons": frontier({k: (r["path"], -r["stable"]["value"]) for k, r in rows.items() if "stable" in r})}}
    (HERE / "balance.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["frontier"]), cases, own)


if __name__ == "__main__":
    main()
