"""Main results of PTAH and DLEA as plain tables and figures, in PTAH-DLEA, from the stored readings.

python panel.py [folder with the figures of the paper]     No number is typed here; the figures need pdftoppm."""
import csv
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "PTAH-DLEA/Results"
ORDER = ("PTAH", "PSANH", "TabICLv2", "Chronos-2", "TSMixer", "SARIMA", "Gradient boosting", "Pooled LSTNet", "Pooled ridge", "Local linear", "Seasonal naive", "Persistence")
VIEWS = ("one quarter", "path")
FIGURES = ("fig_method", "fig_architecture", "fig_evaluation", "fig_example", "fig_relations", "fig_documented_biplots", "fig_parts_heat", "fig_reports")
read = lambda f: json.loads((HERE / f).read_text())  # noqa: E731
n = lambda v, d=3: f"{v:.{d}f}".replace("-0." + "0" * d, "0." + "0" * d) if abs(v) < .5 * 10 ** -d else f"{v:.{d}f}"  # noqa: E731


def accuracy():
    m = read("modern.json")
    t = [m["held out"][v] for v in VIEWS]
    holm = lambda x, k: "" if k == "PTAH" else "<0.001" if x["against PTAH"][k]["wilcoxon holm"] < .001 else n(x["against PTAH"][k]["wilcoxon holm"])  # noqa: E731
    return [["Forecaster", "Error, one quarter", "Mean rank", "Corrected p against PTAH", "Error, path", "Mean rank, path", "Corrected p against PTAH, path", "Horizon 1", "Horizon 2", "Horizon 3", "Horizon 4"],
            *([k, *(c for x in t for c in (n(x["mae"][k]), n(x["mean rank"][k], 2), holm(x, k))), *map(n, m["by horizon"][k])] for k in ORDER)]


def periods():
    m = read("modern.json")["by period"]
    who = [k for k in ORDER if all(k in m[v][t]["error"] for v in VIEWS for t in m[v])]
    return [["Forecaster", *(f"{v}, {t.replace('--', '-')}" for v in VIEWS for t in m[v])], *([k, *(n(m[v][t]["error"][k]) for v in VIEWS for t in m[v])] for k in who), ["Cases", *(m[v][t]["cells"] for v in VIEWS for t in m[v])]]


def claims():
    """What the paper says of the reasons and of the reports, with intervals over economies and years."""
    f, w, o, p = read("full.json"), read("relevance.json")["weight of what the reports state"], read("observed.json")["gains"], "own minus others"
    s = lambda k: f[k]["stability"]["four quarters"]  # noqa: E731
    rows = [("H2", "Confirmed last-year reasons less others of equal size, share that keeps its sign", s("last year")["confirmed against other"]["difference_at_equal_size"]),
            ("H2", "Confirmed levels less others of equal size, share that keeps its sign", s("level")["confirmed against other"]["difference_at_equal_size"]),
            ("H2", "Confirmed last-year reasons less the same number chosen by size", s("last year")["minus rivals of equal number"]["by size"]),
            ("H4", "Documented weight, PTAH less weights from the size of each change, observed sentences", w["observed"]["difference"]),
            ("H4", "The same, estimates and tables count too", w["wide"]["difference"]),
            ("H5", "Statements right, own report less the others, labor inputs", o["statements"]["all"][p]),
            ("H5", "The same, GDP and prices", read("asked_growth.json")[p]), ("H5", "The same, last six inputs", read("asked_outlook.json")[p]),
            ("H5", "The same, 2022-2025, all inputs, second documents", read("second.json")["second documents alone"][p + ", 2022-2025"])]
    return [["Hypothesis", "Quantity", "Value", "Low", "High", "Interval excludes zero"], *([h, q, n(d["value"]), *map(n, d["both"]), "yes" if d["both"][0] > 0 or d["both"][1] < 0 else "no"] for h, q, d in rows)]


def significance():
    m = read("modern.json")["held out"]
    return [{"comparison": f"PTAH against {k}, {'next quarter' if v == VIEWS[0] else 'path of four quarters'}", "test": "Paired Wilcoxon signed-rank test over 28 economies", "p_value": x["wilcoxon"], "p_adjusted": x["wilcoxon holm"], "correction": "Holm over eleven",
             "effect_size": x["difference"], "effect_size_name": "Difference of mean absolute error, points", "ci_low": x["economies resampled"][0], "ci_high": x["economies resampled"][1], "n": 28, "alpha": .05, "hypothesis": "H1", "experiment": "E1"}
            for v in VIEWS for k in ORDER[1:] for x in (m[v]["against PTAH"][k],)]


def write(figures=None, out=OUT):
    (out / "tables").mkdir(parents=True, exist_ok=True)
    for name, rows in {"accuracy": accuracy(), "accuracy_by_period": periods(), "reasons_and_reports": claims()}.items():
        with open(out / f"tables/{name}.csv", "w", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(rows)
    (out / "significance.json").write_text(json.dumps({"tests": significance()}, indent=1) + "\n")
    if figures:
        (out.parent / "figures").mkdir(exist_ok=True)
        for name in FIGURES:
            subprocess.run(["pdftoppm", "-r", "150", "-png", "-singlefile", Path(figures) / f"{name}.pdf", out.parent / "figures" / name], check=True)


if __name__ == "__main__":
    write(*sys.argv[1:2])
