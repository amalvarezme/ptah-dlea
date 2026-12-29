"""Two tables for a person: the reports that were downloaded, with their links, and every quote with what each reader said of it.

PYTHONPATH=../../../src python review_tables.py EVENT_TEXT_FOLDER WORK OUT     writes OUT/report_sources.csv and OUT/quote_review.csv
WORK holds autumn_packets.json. The answers of the person who read 100 quotes come from quote_check.json (quote_check.py)."""
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import asked
import autumn_reading as ar
import autumn_record as rec
import observed as ob
import quote_check as qc

HERE = Path(__file__).resolve().parent
P, D, S = "https://ec.europa.eu/economy_finance/publications", "https://economy-finance.ec.europa.eu/document/download", "https://economy-finance.ec.europa.eu/system/files"
B = "https://repositorio.cepal.org/server/api/core/bitstreams/{}/content"
LINKS = {  # downloads that left no list of sources beside the files
    "ec-2004-autumn": f"{P}/pages/publication481_en.pdf", "ec-2005-autumn": f"{P}/pages/publication435_en.pdf", "ec-2007-autumn": f"{P}/pages/publication9979_en.pdf", "ec-2008-spring": f"{P}/pages/publication12530_en.pdf",
    "ec-2009-autumn": f"{P}/pages/publication16055_en.pdf", "ec-2010-autumn": f"{P}/european_economy/2010/pdf/ee-2010-7_en.pdf", "ec-2011-autumn": f"{P}/european_economy/2011/pdf/ee-2011-6_en.pdf",
    "ec-2012-autumn": f"{P}/european_economy/2012/pdf/ee-2012-7_en.pdf", "ec-2013-autumn": f"{P}/european_economy/2013/pdf/ee7_en.pdf", "ec-2014-autumn": f"{P}/european_economy/2014/pdf/ee7_en.pdf",
    "ec-2015-spring": f"{P}/european_economy/2015/pdf/ee2_en.pdf", "ec-2016-autumn": f"{D}/43f798aa-dcb7-412c-bb52-cfb31d05612a_en?filename=ip038_en.pdf", "ec-2023-spring": f"{S}/2023-05/ip200_en_1.pdf",
    "ec-2023-autumn": f"{S}/2023-12/ip258_en.pdf", "ec-2024-spring": f"{D}/c63e0da2-c6d6-4d13-8dcb-646b0d1927a4_en?filename=ip286_en.pdf", "ec-2024-autumn": f"{D}/7173e7c9-3841-4660-8d6a-a80712932f81_en?filename=ip296_en.pdf",
    "ec-2025-spring": f"{D}/e9de23c8-b161-40d0-9ad7-e04a25500023_en?filename=ip318_en.pdf", "ec-2025-autumn": f"{D}/34538512-fff6-451a-8bbc-4c8d60e4d132_en?filename=ip327_en.pdf",
    "eclac-2017-DOM": B.format("23fa5461-277c-4717-91c9-0e3c25660257"), "eclac-2021-DOM": B.format("f02ffd9c-e05a-40af-90e2-a2640f70daa9")}
COUNTRY = dict(x.split("=") for x in "AUT=Austria;BEL=Belgium;CHE=Switzerland;CHL=Chile;COL=Colombia;CYP=Cyprus;CZE=Czechia;DEU=Germany;DOM=Dominican Republic;FIN=Finland;GRC=Greece;HUN=Hungary;ITA=Italy;LTU=Lithuania;MEX=Mexico;MKD=North Macedonia;MNE=Montenegro;"
               "NLD=Netherlands;NOR=Norway;PER=Peru;POL=Poland;PRT=Portugal;ROU=Romania;SRB=Serbia;SVN=Slovenia;SWE=Sweden;TUR=Turkiye;URY=Uruguay".split(";"))
PUBLISHER = {"dane": "DANE", "bcch": "Banco Central de Chile", "banrep": "Banco de la Republica", "POL": "Narodowy Bank Polski", "bcrp": "Banco Central de Reserva del Peru", "ec-accession": "European Commission", "cuesta-duarte": "Instituto Cuesta Duarte"}
EC, ECLAC = "European Commission", "Economic Commission for Latin America and the Caribbean (ECLAC)"
REVIEW = ("right", "economy in doubt", "differs")  # differs: on the input, the direction, the kind or the quarters
DOUBT = {  # documented quotes on which the person who read the sample differs from the models; the others are in observed.WEAK
    ("CHL-2023", "total"): "one quarter of the year, for the person who read it", ("MNE-2024", "employment"): "gives no quarters, for the person who read it",
    ("DEU-2008", "total"): "gives no quarters, for the person who read it", ("AUT-2020", "total"): "a rise and then a fall"}
ENGLISH = {"Sí": "yes", "No": "no", "Dudoso": "in doubt", "Sube": "rise", "Baja": "fall", "Estable": "stable", "No dice un cambio": "no change stated", "Observado": "observed", "Estimado o proyectado": "estimate", "No queda claro": "unclear", "No se sabe": "unknown"}
PERSON = {"input": "speaks of the input", "economy": "speaks of the economy", "way": "movement", "seen": "kind", "quarters": "quarters covered"}
MARK = {"documented": "documented", "states another movement": "a sentence saw another movement"}


def links(root):
    """Name of each file without its extension, and where it came from."""
    out = {}
    for f in (root / "complementary/ec/sources.txt", root / "complementary/national/sources.txt"):
        out |= {k: v for k, v in (x.split(" ", 1) for x in f.read_text().splitlines() if x.strip())}
    for x in (root / "complementary/eclac/jobs.txt").read_text().splitlines():
        name, url = x.split()
        out[re.sub(r"-\d{1,3}\.pdf$|\.pdf$", "", name) if "whole" not in name else name[:-4]] = url
    return out | LINKS


def source(root, case):
    """File of the report that a case was read from, by the order of autumn_corpus.documents."""
    y, c = case["id"][-4:], case["country"]
    if case["document"].startswith("European"):
        return next(p for p in (root / d / f"ec-{y}-autumn.plain" for d in ("complementary/ec", "old", "recent")) if p.exists())
    if case["document"].startswith("ECLAC"):
        return root / "complementary/eclac" / f"eclac-{y}-{c}.plain"
    return next((root / "complementary/national").glob(f"{c}_{case['issued']}_*.plain"))


def row(root, path, url, **more):
    pdf = path.with_suffix(".pdf")
    f = pdf if pdf.exists() else path
    url, _, note = url.partition(" (")
    return {"local_file": str(f.relative_to(root)), "sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "download_link": url, "note": note.rstrip(")") if url else "the link was not recorded when it was downloaded"} | more


def reports(root, cases):
    """The reports of the 480 cases, one row for each economy and year, and then the ones downloaded and not used in the paper."""
    where, rows, used = links(root), [], set()
    for c in cases:
        p = source(root, c)
        used.add(p.stem)
        pub = EC if c["document"].startswith("European") else ECLAC if c["document"].startswith("ECLAC") else next(v for k, v in PUBLISHER.items() if k in p.stem)
        rows.append(row(root, p, where[p.stem], used_in_paper="yes", case=c["id"], country_code=c["country"], country=COUNTRY[c["country"]], year=c["id"][-4:], document=c["document"], publisher=pub, issued=c["issued"]))
    for f in sorted([*(root / "complementary").glob("e*/*.pdf"), *root.glob("old/*.pdf"), *root.glob("recent/*.pdf")]):
        k = f.stem
        if k in used or k.startswith(("not-the", "x")):
            continue
        name, y, part = [*k.split("-", 2), ""][:3]
        one = part in COUNTRY
        survey = f.parent.name == "recent" and name in ("eclac", "cepal")
        url = json.loads((root / "recent/eclac-sources.json").read_text()).get(k, "") if survey else where.get(k, "")
        url = url or {"cepal-2024": B.format("c196b300-7478-49a5-b69b-1a4e9e6f82f1"), "cepal-2025": B.format("add76980-6b1b-468d-aec1-9c4a72e3d7a0")}.get(k, "")
        title = {"ec": f"European Economic Forecast {part} {y}", "eclac": f"{'Economic Survey' if survey else 'ECLAC Preliminary Overview'} {y}", "cepal": f"ECLAC report, whole region, {y}", "worldbank": f"World Bank report {y} {part}"}[name]
        rows.append(row(root, f, url, used_in_paper="no", case="", country_code=part if one else "several", country=COUNTRY[part] if one else "several economies", year=y, document=title,
                        publisher={"ec": EC, "worldbank": "World Bank"}.get(name, ECLAC), issued=""))
    listed = [x for f in sorted(root.glob("national*/sources-*.json")) for x in json.loads(f.read_text()) if "file" in x]
    bench = {x["file"]: x for f in sorted(HERE.parent.glob("episode-causes*/sources.json")) for v in json.loads(f.read_text()).values() if isinstance(v, list) for x in v if isinstance(x, dict) and "file" in x}
    known = {x["file"]: x for x in listed}
    for f in sorted([*root.glob("national*/*.pdf"), *(root / "complementary/national").glob("*.pdf")]):
        if f.stem in used:
            continue
        x, (c, day, slug) = known.get(f.name) or bench.get(f.name) or {}, f.stem.split("_", 2)
        rows.append(row(root, f, x.get("url") or where.get(f.stem, ""), used_in_paper="no", case="", country_code=c, country=COUNTRY.get(c, c), year=day[:4], document=x.get("title", slug.replace("-", " ")), publisher=x.get("publisher") or next((v for k, v in PUBLISHER.items() if k in f.stem), ""), issued=x.get("published", day)))
    for f in sorted((root / "imf-raw").glob("*.RDS")):
        rows.append(row(root, f, "https://doi.org/10.7910/DVN/CN0PR9 (text of the reports of the International Monetary Fund, CC0 1.0)", used_in_paper="no", case="", country_code=f.stem, country=COUNTRY[f.stem], year="", document="Text of IMF country reports",
                        publisher="International Monetary Fund", issued=""))
    return rows


def flat(t):
    t = re.sub(r"\s+", " ", t).strip()
    return "'" + t if t.startswith(("=", "+", "-", "@")) else t  # a spreadsheet would read it as a formula


def person():
    """What the person answered on each sampled reason, and how it compares with the models; the decoys are left out."""
    given, _, key = qc.stored(json.loads((HERE / "quote_check.json").read_text())["rows"], json.loads((HERE / "observed.json").read_text())["rows"])
    out = {}
    for k in key:
        if not k["decoy"]:
            a = given[k["id"]]
            same = a["input"] == "Sí" and qc.WAY[a["way"]] == k["stated"] and a["seen"] == "Observado" and a["quarters"] in ("2", "3", "4")
            out[k["case"], k["input"]] = {f"person: {n}": ENGLISH.get(a[q], a[q]) for q, n in PERSON.items()} | {"human_review": REVIEW[2] if not same else REVIEW[0] if a["economy"] == "Sí" else REVIEW[1], "human_comment": flat(a["comment"] or "")}
    return out


def quote_rows(cases, raw, done, inputs, link):
    """Rows of one set of answers: `raw` {reader: {case: answer}}, `done` {(case, input): mark}, `link` gives the address of the document of a case."""
    out = []
    for c in cases:
        answers = [raw[m][c["id"]] for m in ar.READERS]
        wide, seen = [ar.checked(c, a, inputs) for a in answers], [ob.observed(c, a, inputs) for a in answers]
        for v in inputs:
            said = [a["variables"][v] for a in answers]
            if all(s["direction"] == "not_stated" for s in said):
                continue
            r = done[c["id"], v]
            own = r["class"] in MARK
            reads = seen if own else wide
            x = {"id": f"{c['id']}-{v}".replace(" ", "_"), "country": COUNTRY[c["country"]], "year": c["id"][-4:], "input": v, "last_year_from": quarter(c["end"] - 4), "last_year_to": quarter(c["end"]),
                 "movement_in_the_data": r["moved"], "document": c["document"], "issued": c["issued"], "download_link": link(c),
                 "quote": flat(r["quote"]), "statement_of_the_majority": r["stated"], "quarters_covered": r["quarters"],
                 "readers_with_that_statement": sum(z[v][0] == r["stated"] for z in reads) if r["stated"] != "not_stated" else 0, "mark_in_the_paper": MARK.get(r["class"], r["class"]),
                 "known_doubt": ob.WEAK.get((c["id"], v)) or DOUBT.get((c["id"], v), "")}
            for m, s, w in zip(ar.READERS, said, wide):
                k = m.replace("-medium", "")
                none = s["direction"] == "not_stated"
                x |= {f"{k}: statement": s["direction"], f"{k}: from": s["from_quarter"], f"{k}: to": s["to_quarter"], f"{k}: kind": "" if none else s["kind"],
                      f"{k}: quote found in the report": "" if none else "yes" if w[v][0] != "not_stated" else "no", f"{k}: quote": "" if none else flat(s["quote"])}
            out.append(x)
    return out


def quotes(root, cases):
    """One row for each reason on which at least one reader gave a quote."""
    where, out, read = links(root), [], person()
    blank = dict.fromkeys([*(f"person: {n}" for n in PERSON.values()), "human_review", "human_comment"], "")
    sets = (("observed.json", "autumn", ar.V), ("asked.json", "asked", asked.V), ("asked_growth.json", "asked_growth", list(asked.GROWTH)), ("asked_outlook.json", "asked_outlook", list(asked.OUTLOOK)))
    for file, name, inputs in sets:
        raw = {m: {x["id"]: x["answer"] for x in map(json.loads, (HERE / f"{name}_{m}.jsonl").read_text().splitlines())} for m in ar.READERS}
        done = {(r["case"], r["input"]): r for r in json.loads((HERE / file).read_text())["rows"]}
        out += [x | read.get((x["id"].rsplit("-", 1)[0], x["input"]), blank) for x in quote_rows(cases, raw, done, inputs, lambda c: where[source(root, c).stem].partition(" (")[0])]
    return out


def quarter(e):
    return f"{e // 4}Q{e % 4 + 1}"


def write(path, rows, first=()):
    names = [*first, *(k for k in rows[0] if k not in first)]
    with path.open("w", newline="", encoding="utf-8-sig") as f:  # the mark lets Excel read the accents
        w = csv.DictWriter(f, names)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    root, work, to = map(Path, sys.argv[1:4])
    cases = [c for c in json.loads((work / "autumn_packets.json").read_text()) if not c["id"].startswith("decoy")]
    a, b = reports(root, cases), quotes(root, cases)
    to.mkdir(parents=True, exist_ok=True)
    write(to / "report_sources.csv", a, ("used_in_paper", "case", "country_code", "country", "year", "document", "publisher", "issued", "download_link"))
    write(to / "quote_review.csv", b)
    print(len(a), "reports", sum(r["used_in_paper"] == "yes" for r in a), "used", sum(not r["download_link"] for r in a), "without a link;", len(b), "reasons with a quote")
