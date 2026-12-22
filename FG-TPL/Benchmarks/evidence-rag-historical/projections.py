"""Unemployment projections of the European Commission read with rules from its annex table.  Exploratory, historical cases only.

Run from the root of the repository with PYTHONPATH=src.  Writes projections.json beside this script.
"""
import json
import re
import subprocess
from pathlib import Path

import numpy as np

from FG_TPL_Benchmark import episode_causes as ec
from FG_TPL_Benchmark import evidence_rag as er

HERE, CACHE = Path(__file__).parent, Path("../../.papersmith/cache/oe1-r05")
EUROPE = "AUT BEL CHE CYP CZE DEU FIN GRC HUN ITA LTU MKD MNE NLD NOR POL PRT ROU SRB SVN SWE TUR".split()
TITLE = re.compile(r"TABLE \d+ ?:\s+(?:Number of unemployed|Unemployment rate).*labour force", re.I)
ALIAS = {"Czechia": "Czech Republic", "The Netherlands": "Netherlands", "Türkiye": "Turkey"}


def columns(head: list[str]) -> dict[int, int]:
    """Column of each year in the newest forecast.  Editions up to 2009 print each forecast year twice, the newest one second."""
    k = next(i for i, x in enumerate(head) if re.search(r"\d{4}-\d\d\b", x))
    names = re.findall(r"(?:19|20)\d\d-\d\d\b|\b[IVX]+-20\d\d\b|\b20\d\d\b", head[k])
    pairs = [int(y) for y in re.findall(r"\b20\d\d\b", head[k - 1])]
    out, n, last = {}, 0, 0
    for i, x in enumerate(names):
        if re.match(r"[IVX]+-", x):
            n += 1
            if n % 2 == 0:
                out[pairs[n // 2 - 1]] = i
        elif "-" not in x:
            if int(x) <= last:  # the block of the previous edition starts here
                break
            last = int(x)
            out[last] = i
    return out


def table(text: str) -> dict[str, dict[int, float]]:
    """Unemployment rate by country and year from the annex table."""
    lines = text.splitlines()
    for i in (i for i, x in enumerate(lines) if TITLE.search(x)):
        body = next((j for j in range(i + 1, i + 10) if re.match(r"\s*Belgium\s", lines[j])), None)
        if body is None:
            continue
        at, out = columns([x for x in lines[i + 1:body] if x.strip()]), {}
        for row in lines[body:body + 60]:
            if re.match(r"\s*TABLE", row, re.I):
                break
            m = re.match(r"\s*(\D+?)\s{2,}((?:(?:-?\d+\.\d|:|-)\s*)+)$", row)
            v = m[2].split() if m else []
            if len(v) > max(at.values()):
                out.setdefault(m[1].strip(), {y: float(v[k]) for y, k in at.items() if v[k] not in ":-"})
        return out
    return {}


def main():
    tables = {}
    for pdf in sorted((CACHE / "event-text/old").glob("ec-*.pdf")):
        _, y, season = pdf.stem.split("-")
        if 2008 <= int(y) <= 2015:
            t = table(subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True, check=True).stdout)
            tables[4 * int(y) + (3 if season == "autumn" else 1)] = t
            print(pdf.stem, len(t), "rows", {n: {k: v for k, v in t.get(n, {}).items() if k >= int(y)} for n in ("Belgium", "Turkey")}, sorted({ALIAS.get(ec.NAMES[c], ec.NAMES[c]) for c in EUROPE} - set(t)))
    packets = json.loads((CACHE / "evidence-rag/packets.json").read_text())
    raw = {r["id"]: r["answer"] for r in map(json.loads, (HERE / "claude-opus-5-6.jsonl").read_text().splitlines())}
    rows, compared = [], []
    for c in packets:
        y = c["end"] // 4
        for q in sorted((q for q in tables if c["end"] - 3 <= q <= c["end"] + 1), reverse=True):
            name = ec.NAMES[c["country"]]
            r = tables[q].get(ALIAS.get(name, name), {})
            if y in r and y + 1 in r:
                rows.append({"id": c["id"], "country": c["country"], "edition": q, "change": round(r[y + 1] - r[y], 2), "target": c["target"], "forecast": c["forecast"]})
                if (m := er.checked(c, raw[c["id"]])["projection"]) is not None:
                    compared.append((c["id"], round(m, 2), rows[-1]["change"], raw[c["id"]]["projection"]["document"]))
                break
    p, y, f, co = (np.array([r[k] for r in rows]) for k in ("change", "target", "forecast", "country"))
    own, off, avg = np.abs(f - y), np.abs(p - y), np.abs((f + p) / 2 - y)
    gap = np.abs(f - p)
    from scipy.stats import spearmanr
    out = {"cases": len(rows), "economies": len(set(co)), "with_a_model_reading": len(compared), "same_change_within_0.1": sum(abs(a - b) < 0.11 for _, a, b, _ in compared),
           "differences": [x for x in compared if abs(x[1] - x[2]) >= 0.11],
           "mae": {"own": own.mean(), "official": off.mean(), "average": avg.mean(), "no_change": np.abs(y).mean()},
           "average_minus_own": [(avg - own).mean(), *er.boot(avg - own, co, 2000)], "official_minus_own": [(off - own).mean(), *er.boot(off - own, co, 2000)],
           "gap_error_corr": spearmanr(gap, own)[0], "same_sign": float((np.sign(f) == np.sign(p)).mean()),
           "mae_small_gap": own[gap <= np.median(gap)].mean(), "mae_large_gap": own[gap > np.median(gap)].mean(), "by_year": {int(k): int(sum(int(r["id"][-4:]) == k for r in rows)) for k in er.YEARS}}
    out = json.loads(json.dumps(out, default=float))
    (HERE / "projections.json").write_text(json.dumps({**out, "rows": rows}, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
