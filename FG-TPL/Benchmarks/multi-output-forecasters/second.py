"""A second public document for each explained case, beside the autumn report, which keeps its quotes and marks.  Rule in the task log (L329), fixed before reading.

PYTHONPATH=../../../src python second.py packets EVENT_TEXT_FOLDER WORK     cases and decoys, in WORK/autumn_packets.json
PYTHONPATH=../../../src python second.py read WORK MODEL WORKERS            appends to second_MODEL.jsonl; a run can resume
PYTHONPATH=../../../src python second.py score WORK                         writes second.json
PYTHONPATH=../../../src python second.py tables EVENT_TEXT_FOLDER WORK      writes second_sources.csv and second_quotes.csv in Reports, beside the two tables of the first documents

The document is the chapter in the spring edition of the year after of the European Economic Forecast or, where it has none, the national document
issued closest to the end of the year of the origin, from October to September.  Readers, form, checks and vote are those of autumn_reading.py, with the 13 inputs in one call."""
import csv
import json
import re
import sys
from pathlib import Path

import asked as ask
import autumn_reading as ar
import common as cm
import numpy as np
from FG_TPL_Benchmark import episode_causes as ec
from FG_TPL_Benchmark.evidence_rag import MEANING, chunks

HERE = Path(__file__).resolve().parent
ALL = MEANING | ask.MEANING | ask.GROWTH | ask.OUTLOOK
EARLIER = MEANING | ask.MEANING | ask.GROWTH  # the 13 inputs of `read`; the other six are asked with asked.py read WORK MODEL WORKERS second_outlook (L348)
DECOYS = 10
FOLDERS = ("spring", "complementary/ec", "old", "recent")
EFTA = re.compile(r"\f\s*\d{1,2}\.\s+EFTA\n(.{2000,20000}?)(?=\f\s*\d{1,2}\.\s+[A-Z])", re.S)


def chapters(root, year):
    """{economy: chapter} of the spring edition of `year`."""
    f = next((p for d in FOLDERS if (p := root / d / f"ec-{year}-spring.plain").exists()), None)
    text = f.read_text(errors="ignore").replace("İ", "I")[20000:] if f else ""  # the table of contents also names the economies
    out = dict(ec.ec_chapters(text))
    if m := EFTA.search(text):
        out["CHE"] = out["NOR"] = m[1]
    return out


def nearest(dates, year):
    """Position of the date (YYYY-MM) closest to December of `year` between October and September of the year after; None if there is none."""
    far = {i: abs((int(t[:4]) - year) * 12 + int(t[5:7]) - 12) for i, t in enumerate(dates) if f"{year}-10" <= t[:7] <= f"{year + 1}-09"}
    return min(far, key=far.get) if far else None


def national(root):
    """{economy: [(date, title, text file)]} of the documents that the first reading did not use."""
    out = {}
    for r in csv.DictReader((HERE.parents[1] / "Reports/report_sources.csv").open(encoding="utf-8-sig")):
        f = (root / r["local_file"]).with_suffix(".plain")
        if r["used_in_paper"] == "no" and re.match(r"\d{4}-\d\d", r["issued"]) and f.exists():
            out.setdefault(r["country_code"], []).append((r["issued"], r["document"], f))
    return out


def packets(root, first):
    spring, other, out = {y: chapters(root, y) for y in range(2009, 2027)}, national(root), []
    for c in (c for c in first if not c["id"].startswith("decoy")):
        year = int(c["id"][-4:])
        if text := spring[year + 1].get(c["country"]):
            name, day = f"European Economic Forecast spring {year + 1}", f"{year + 1}-05"
        else:
            rows = other.get(c["country"], [])
            if (k := nearest([r[0] for r in rows], year)) is None:
                continue
            day, name, text = rows[k][0], rows[k][1], rows[k][2].read_text(errors="ignore")
        text = re.sub(r"[ \t]+", " ", text)
        if len(text) > ar.LIMIT:
            text = "\n\n".join(p["text"] for p in chunks([{"id": name, "quarter": c["end"], "text": text}], c["end"]))[:ar.LIMIT]
        if len(text) > 500:
            out.append({"id": c["id"], "country": c["country"], "end": c["end"], "document": name, "issued": day, "text": text})
    rng = np.random.default_rng(329)
    for k in rng.choice(len(out), DECOYS, replace=False):
        a = out[k]
        b = out[rng.choice([j for j, x in enumerate(out) if x["end"] == a["end"] and x["text"] != a["text"]])]
        out.append(a | {"id": f"decoy-{a['id']}", "document": b["document"], "issued": b["issued"], "text": b["text"]})
    return out


def joined(first, second):
    """Marks with two documents, from the classes of a reason in each ("" without a second document): documented by either, only by the second, and told in opposite ways."""
    a, b = np.array(first) == "documented", np.array(second) == "documented"
    other = "states another movement"
    return {"either": a | b, "only the second": b & ~a, "both": a & b, "opposed": (a & (np.array(second) == other)) | (b & (np.array(first) == other))}


def answers():
    """{reader: {case: answer}} with the inputs of both sets of questions together."""
    out = {}
    for r in ar.READERS:
        parts = [{x["id"]: x["answer"]["variables"] for x in map(json.loads, (HERE / f"{s}_{r}.jsonl").read_text().splitlines())} for s in ("second", "second_outlook")]
        assert set(parts[0]) == set(parts[1]), f"{r}: a document was asked only one set of questions"
        out[r] = {k: {"variables": parts[0][k] | parts[1][k]} for k in parts[0]}
    return out


def score(work):
    import full as fu
    import hybrid as hy
    import observed as ob
    from collections import Counter

    d, p = fu.ip.data("D"), fu.wd.load("D")
    idx = p["idx"]
    co, year, n = d["country"][idx], d["end"][idx] // 4, len(fu.NAMES)
    ids = [f"{d['names'][c]}-{y}" for c, y in zip(co, year)]
    old = {(r["case"], r["input"]): r for part in fu.wd.answers() for r in part}
    cases = {c["id"]: c for c in json.loads((work / "autumn_packets.json").read_text())}
    raw = answers()
    V = list(ALL)
    new = {(r["case"], r["input"]): r for k in ids if k in cases for r in ask.classes(cases[k], [raw[m][k] for m in ar.READERS], {v: old[k, v]["moved"] for v in V}, V)}
    grid = lambda rows, field: np.array([[rows[k, v][field] if (k, v) in rows else "" for v in fu.NAMES] for k in ids])  # noqa: E731
    first, second, word = grid(old, "class"), grid(new, "class"), grid(old, "moved")
    marks, has = joined(first, second), np.array([k in cases for k in ids])
    value, sure, stable = fu.wd.marks(p)
    part, firm, kept = value[:, :, fu.LAST, fu.H4], sure[:, :, fu.LAST, fu.H4], stable[:, :, fu.LAST, fu.H4]
    size = np.abs(part)
    weight = lambda on, js=slice(None): ((size * on)[:, js].sum(1) / size[:, js].sum(1))  # noqa: E731
    one = first == "documented"
    out = {"cases": len(ids), "cases with a second document": int(has.sum()), "of the Commission": sum("European" in cases[k]["document"] for k in ids if k in cases), "inputs": n}
    for name, js in (("all inputs", fu.READ), ("labor inputs", fu.LABOR), ("GDP and prices", np.isin(fu.NAMES, ("output", "prices"))), ("expectations, vacancies and institutions", np.isin(fu.NAMES, list(ask.OUTLOOK)))):
        view = {k: {"reasons": int(m[:, js].sum()), "confirmed too": int((m & firm)[:, js].sum()), "cases": int(m[:, js].any(1).sum()), "weight": float(weight(m, js).mean())} for k, m in (("one document", one), ("two documents", marks["either"]))}
        gain = weight(marks["either"], js) - weight(one, js)
        out[name] = view | {"gain in weight": hy.interval(lambda w, g=gain: (w @ g) / w.sum(), co, year), "only the second": int(marks["only the second"][:, js].sum()), "in both": int(marks["both"][:, js].sum()), "opposed": int(marks["opposed"][:, js].sum())}
    out["grades with two documents"] = fu.grades(part[:, fu.READ], firm[:, fu.READ], marks["either"][:, fu.READ], kept[:, fu.READ])
    out["documented by input"] = {v: {"one": int(one[:, j].sum()), "two": int(marks["either"][:, j].sum())} for j, v in enumerate(fu.NAMES)}
    stated = np.array([[new[k, v]["stated"] if (k, v) in new and new[k, v]["class"] in ("documented", "states another movement") else "not_stated" for v in fu.NAMES] for k in ids])
    keep = (stated != "not_stated") & (word != "unknown")
    own, less = ob.accuracy(keep, lambda i, j, q=None: (stated[i, j] if q is None else stated[q, j]) == word[i, j], year, co)
    beyond = lambda m: hy.interval(lambda w, z=np.where(m[:, None], less, np.nan): np.nansum(w[:, None] * z) / (w[:, None] * ~np.isnan(z)).sum(), co, year)  # noqa: E731
    out["second documents alone"] = {"observed statements": int(keep.sum()), "right": float(own[keep].mean()), "own minus others": beyond(has), "own minus others, 2022-2025": beyond(year >= 2022)}
    out["quotes found in the text"] = {m: float(np.mean([ar.checked(cases[k], a[k], V)[v][0] != "not_stated" for k in ids if k in cases for v in V if a[k]["variables"][v]["direction"] != "not_stated"])) for m, a in raw.items()}
    out["decoys with any statement"] = {m: sum(any(x["direction"] != "not_stated" for x in a[k]["variables"].values()) for k in cases if k.startswith("decoy")) for m, a in raw.items()}
    said = {m: [ar.checked(cases[k], a[k], V)[v][0] for k in ids if k in cases for v in V] for m, a in raw.items()}
    out["kappa of the direction"] = {f"{a} / {b}": ar.kappa(said[a], said[b]) for i, a in enumerate(said) for b in list(said)[i + 1:]}
    out["classes of the second documents"] = dict(Counter(r["class"] for r in new.values()))
    (HERE / "second.json").write_text(json.dumps(out | {"rows": [r | {"id": k} for (k, _), r in new.items()]}, indent=0, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=1))


U, V = "https://ec.europa.eu/economy_finance/publications", "https://economy-finance.ec.europa.eu/document/download"
LINKS = {2009: f"{U}/pages/publication15048_en.pdf", 2010: f"{U}/european_economy/2010/pdf/ee-2010-2_en.pdf", 2011: f"{U}/european_economy/2011/pdf/ee-2011-1_en.pdf", 2012: f"{U}/european_economy/2012/pdf/ee-2012-1_en.pdf",
         2013: f"{U}/european_economy/2013/pdf/ee2_en.pdf", 2014: f"{U}/european_economy/2014/pdf/ee3_en.pdf", 2016: f"{V}/9648c92f-8387-476a-9233-022dc30cb6b0_en?filename=ip025_en.pdf",
         2018: f"{V}/10314fe5-2622-4986-a0fb-ac5e27cc6562_en?filename=ip077_en.pdf", 2026: f"{V}/3360898c-cd40-46c0-b170-7adfcb993add_en?filename=ip341_en.pdf"}  # editions downloaded for this reading; the others are in report_sources.csv


def tables(root, work):
    """The document of each case with its address, and its quotes with what each reader said."""
    import hashlib

    import review_tables as rt

    to = HERE.parents[1] / "Reports"
    cases = [c for c in json.loads((work / "autumn_packets.json").read_text()) if not c["id"].startswith("decoy")]
    known, other = {}, national(root)
    for r in csv.DictReader((to / "report_sources.csv").open(encoding="utf-8-sig")):
        known.setdefault((r["document"], r["issued"]), r)
        known.setdefault(r["document"], r)
    rows, link = [], {}
    for c in cases:
        if c["document"].startswith("European Economic Forecast spring"):
            y = int(c["document"][-4:])
            f, url, who = next(p for d in FOLDERS if (p := root / d / f"ec-{y}-spring.plain").exists()), LINKS.get(y) or known[c["document"]]["download_link"], rt.EC
        else:
            f = next(x[2] for x in other[c["country"]] if x[:2] == (c["issued"], c["document"]))
            r = known[c["document"], c["issued"]]
            url, who = r["download_link"], r["publisher"]
        f = f.with_suffix(".pdf") if f.with_suffix(".pdf").exists() else f
        link[c["id"]] = url
        rows.append({"case": c["id"], "country_code": c["country"], "country": rt.COUNTRY[c["country"]], "year": c["id"][-4:], "document": c["document"], "publisher": who, "issued": c["issued"], "download_link": url,
                     "local_file": str(f.relative_to(root)), "sha256": hashlib.sha256(f.read_bytes()).hexdigest()})
    raw = answers()
    done = {(r["case"], r["input"]): r for r in json.loads((HERE / "second.json").read_text())["rows"]}
    said = [{k: v for k, v in x.items() if k != "known_doubt"} for x in rt.quote_rows(cases, raw, done, list(ALL), lambda c: link[c["id"]])]  # the known doubts are on quotes of the first documents
    rt.write(to / "second_sources.csv", rows)
    rt.write(to / "second_quotes.csv", said)
    print(len(rows), "documents of cases", sum(not r["download_link"] for r in rows), "without a link;", len(said), "reasons with a quote")


if __name__ == "__main__":
    if sys.argv[1] == "packets":
        root, work = Path(sys.argv[2]), Path(sys.argv[3])
        work.mkdir(parents=True, exist_ok=True)
        p = packets(root, json.loads((root.parent / "autumn-reading/autumn_packets.json").read_text()))
        (work / "autumn_packets.json").write_text(json.dumps(p, ensure_ascii=False))
        print(len(p), "of the Commission", sum("European" in x["document"] for x in p), np.percentile([len(x["text"]) for x in p], [0, 50, 95, 100]))
    elif sys.argv[1] == "read":
        ar.read(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), "second", meaning=EARLIER, events=False)
    elif sys.argv[1] == "tables":
        tables(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        score(Path(sys.argv[2]))
