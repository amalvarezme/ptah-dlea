"""Which forecast cases have a report of the same series, published after the third quarter closed, and what it says about labour in that year.

The European Economic Forecast of autumn covers Europe and the ECLAC Preliminary Overview covers Latin America; one report per economy and year;
a national report fills the gaps.
PYTHONPATH=../../../src python autumn_corpus.py EVENT_TEXT_FOLDER     writes autumn_corpus.json"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import common as cm
import quarters_read as qr
from FG_TPL_Benchmark import episode_causes as ec

HERE, LATIN = Path(__file__).resolve().parent, ("CHL", "COL", "DOM", "MEX", "PER", "URY")
ISSUED = {2008: "2008-12", 2009: "2009-12", 2010: "2011-01", 2011: "2012-02", 2012: "2013-01", 2013: "2014-01", 2014: "2014-12", 2015: "2016-01", 2016: "2016-12", 2017: "2018-02", 2018: "2019-01",
          2019: "2019-12", 2020: "2021-02", 2021: "2022-01", 2022: "2023-03", 2023: "2023-12", 2024: "2025-05", 2025: "2025-12"}  # dates of the ECLAC repository
WORDS = {"total": r"unemployment|desempleo|desocupaci", "youth": r"youth unemploy|young people|desempleo juvenil|j[oó]venes", "education": r"low[- ]skilled|low education|baja (?:educaci|calificaci)",
         "participation": r"participation|labour force|activity rate|participaci[oó]n|poblaci[oó]n activa", "employment": r"\bemployment|jobs?\b|\bempleo|ocupaci[oó]n|ocupados", "long_term": r"long-term unemploy|larga duraci"}


def documents(root):
    """Text by economy and year."""
    out = {}
    for y in range(2008, 2026):
        f = next((p for p in (root / d / f"ec-{y}-autumn.plain" for d in ("complementary/ec", "old", "recent")) if p.exists()), None)
        text = f.read_text(errors="ignore").replace("İ", "I")[20000:] if f else ""  # the table of contents also names the economies
        name = f"European Economic Forecast autumn {y}", f"{y}-11"
        for c, t in ec.ec_chapters(text).items():
            out[c, y] = (*name, t)
        if m := re.search(r"\f\s*\d{1,2}\.\s+EFTA\n(.{2000,20000}?)(?=\f\s*\d{1,2}\.\s+[A-Z])", text, re.S):  # one chapter for both economies, without fixed subtitles
            out["CHE", y] = out["NOR", y] = (*name, m[1])
        for c in LATIN:
            f = root / "complementary/eclac" / f"eclac-{y}-{c}.plain"
            if f.exists():
                out[c, y] = (f"ECLAC Preliminary Overview {y}", ISSUED[y], f.read_text(errors="ignore"))
    for f in sorted((root / "complementary/national").glob("*.plain")):  # economies that both series miss in that year
        c, day, slug = f.stem.split("_", 2)
        out.setdefault((c, int(day[:4])), (f"National report {slug}", day, f.read_text(errors="ignore")))
    return out


def about(text, year):
    """Sentences on each input that name the year or a part of it; tables are dropped."""
    s = [x for x in re.split(r"(?<=[.;])\s+", re.sub(r"\s+", " ", text)) if len(x) < 700 and not ec.tabular(x) and re.search(rf"{year}|this year|(?:first|second|third) quarter|half of the year|este año|(?:primer|segundo|tercer) trimestre", x)]
    return {v: sum(bool(re.search(p, x, re.I)) for x in s) for v, p in WORDS.items()}


if __name__ == "__main__":
    docs, d = documents(Path(sys.argv[1])), cm.load()
    i = qr.load()["idx"]
    cases = [(str(d["names"][c]), int(e) // 4) for c, e in zip(d["country"][i], d["end"][i])]
    rows = {f"{c}-{y}": {"document": docs[c, y][0], "issued": docs[c, y][1], "sentences": about(docs[c, y][2], y)} for c, y in cases if (c, y) in docs}
    missing = [f"{c}-{y}" for c, y in cases if (c, y) not in docs]
    out = {"cases": len(cases), "with a report": len(rows), "missing": missing, "issued by December": sum(r["issued"] <= f"{k[-4:]}-12" for k, r in rows.items()),
           "with a sentence": {v: sum(r["sentences"][v] > 0 for r in rows.values()) for v in WORDS}, "by year": {y: [sum(k.endswith(str(y)) for k in rows), n] for y, n in sorted(Counter(y for _, y in cases).items())}, "rows": rows}
    (HERE / "autumn_corpus.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}))
