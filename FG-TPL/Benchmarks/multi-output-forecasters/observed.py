"""Reports with an observed movement as the document (rule L82, set after the review of r14, so it is a description and not a test).

A reader's statement counts if its quote is a sentence about a movement that had already happened, outside tables; a document needs two readers and at
least two of the four quarters.  Estimates for the year and rows of tables are counted apart.
PYTHONPATH=../../../src python observed.py WORK     writes observed.json"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import autumn_reading as ar
import autumn_record as rec
import common as cm
import explain as ex
import hybrid as hy
import numpy as np
import quarters_read as qr

HERE, V, NONE = Path(__file__).resolve().parent, ar.V, ("not_stated", 0, "none")
WEAK = {  # quotes named by the review of r15 that do not show the movement of the input; they stay in the record with this note
    ("PER-2021", "employment"): "compares with 2019", ("ITA-2011", "youth"): "a level", ("URY-2023", "participation"): "compares with the years before the pandemic", ("COL-2010", "employment"): "cut before its figure",
    ("PRT-2017", "long_term"): "speaks of a rate, the input is a share", ("CYP-2018", "long_term"): "speaks of a rate, the input is a share"}
RATE = re.compile(r"employment rate|tasa de (?:empleo|ocupaci)|taxa de|occupation rate", re.I)
KINDS = ("documented", "states another movement", "only an estimate for the year", "only a row of a table", "estimate or table that states another", "another period", "not stated", "no data")


def observed(case, answer):
    """The statements of one reader that are sentences about an observed movement."""
    out = ar.checked(case, answer)
    return {v: s if s[2] == "observed" and not ar.block(answer["variables"][v]["quote"]) else NONE for v, s in out.items()}


def kind(row, said, quarters):
    """Class of a reason: first what observed sentences say of its period, then what the wider rule of r14 had found."""
    if row["moved"] == "unknown":
        return "no data"
    if said != "not_stated" and quarters >= 2:
        return "documented" if said == row["moved"] else "states another movement"
    if row["status"] == "documented":
        return "only a row of a table" if row["kind"] == "table" else "only an estimate for the year"
    if row["status"] in ("opposite", "stable or not"):
        return "estimate or table that states another"
    return "another period" if row["status"] == "background" or said != "not_stated" else "not stated"


def gain(weight, right, other, year, co, region=None):
    """Documented share of each case, and that share less the mean with the reports of the other economies of its year (and region)."""
    a = weight / np.maximum(weight.sum(1, keepdims=True), 1e-12)
    own = (a * right).sum(1)
    peers = [(year == year[i]) & (co != co[i]) & (True if region is None else region == region[i]) for i in range(len(a))]
    return own, own - np.array([(a[i] * other(i, p)).sum(1).mean() if p.any() else np.nan for i, p in enumerate(peers)])


def main(work):
    data = {c["id"]: c for c in json.loads((work / "autumn_packets.json").read_text())}
    raw = [{x["id"]: x["answer"] for x in map(json.loads, (HERE / f"autumn_{r}.jsonl").read_text().splitlines())} for r in ar.READERS]
    rows = json.loads((HERE / "autumn_record.json").read_text())["rows"]
    d, q = cm.load(), qr.load()
    idx = q["idx"]
    co, year, region, change = d["country"][idx], d["end"][idx] // 4, d["region"][idx], qr.moves(d, idx)[1]
    ids = [f"{d['names'][c]}-{y}" for c, y in zip(co, year)]
    assert ids == [r["case"] for r in rows[::6]]
    alone = [[observed(data[k], a[k]) for k in ids] for a in raw]
    most = [ar.majority(r) for r in zip(*alone)]
    e = ex.load(("trees", "timexer"))
    word = e["word"][np.isin(e["idx"], idx)]

    for n, r in enumerate(rows):
        k, v = divmod(n, 6)
        said, quarters, _ = most[k][V[v]]
        r["class"] = kind(r, said, quarters)
        if r["class"] in ("documented", "states another movement"):
            near = [(abs(a[k][V[v]][1] - quarters), m) for m, a in enumerate(alone) if a[k][V[v]][0] == said]
            r |= {"stated": said, "quarters": quarters, "kind": "observed", "quote": raw[min(near)[1]][ids[k]]["variables"][V[v]]["quote"]}

    weights = {"forecaster": np.abs(qr.value(q)[:, :, 1, 3]), "trees": np.abs(q["trees_owen"][:, :, 1, 3]), "transformer": np.abs(q["timexer_owen"][:, :, 1, 3]), "no forecaster": np.nan_to_num(np.abs(change / np.nanstd(change, 0)))}
    both = lambda z, m=slice(None): (lambda i: {"value": i["value"], "both": i["both"]})(hy.interval(lambda w: np.nansum(w * z[m]) / w[~np.isnan(z[m])].sum(), co[m], year[m]))

    def read(reads, name="forecaster", cols=slice(None), where=None):
        said, n = (np.array([[x[v][k] for v in V] for x in reads]) for k in (0, 1))
        keep = (said != "not_stated") & (n >= 2)
        return gain(weights[name][:, cols], (keep & (said == word))[:, cols], lambda i, p: (keep[p] & (said[p] == word[i]))[:, cols], year, co, where)

    own, more = read(most)
    free = read(most, "no forecaster")[1]
    december = np.array([data[k]["issued"] <= f"{k[-4:]}-12" for k in ids])
    res = {"documented share": both(own), "own minus others": both(more), "no forecaster, own minus others": both(free), "forecaster minus no forecaster": both(more - free),
           "against economies of its region": both(read(most, where=region)[1]), "without the total": both(read(most, cols=slice(1, None))[1]), "issued by December": both(more, december),
           "2008-2016": both(more, year <= 2016), "2017-2025": both(more, year > 2016), **{f"weights of the {k}": both(read(most, k)[1]) for k in ("trees", "transformer")},
           **{f"reader {m}": both(read(a)[1]) for m, a in zip(ar.READERS, alone)}}
    # after the review of r15: by source of the report, and without the weak quotes or those that count people
    source = np.array(["Commission" if data[k]["document"].startswith("European Economic Forecast") else "ECLAC or national" for k in ids])
    same = read(most, where=source)[1]
    res["by source"] = {k: {"cases": int(m.sum()), "documented share": both(own, m), "own minus others": both(more, m), "own minus others of the same kind of source": both(same, m)} for k in np.unique(source) for m in [source == k]} | {"all": {"own minus others of the same kind of source": both(same)}}
    ok = [r for r in rows if r["class"] == "documented"]
    for r in rows:
        if note := WEAK.get((r["case"], r["input"])):
            assert r["class"] == "documented", (r["case"], r["class"])
            r["note"] = note
    drop = lambda f: [{v: NONE if f(rows[6 * k + j]) else x[v] for j, v in enumerate(V)} for k, x in enumerate(most)]  # noqa: E731
    people = lambda r: r["class"] in ("documented", "states another movement") and r["input"] == "employment" and not RATE.search(r["quote"].replace("unemployment", ""))  # noqa: E731
    res["without the weak quotes"], res["without employment quotes that name no rate"] = both(read(drop(lambda r: "note" in r))[1]), both(read(drop(people))[1])
    count = lambda f: dict(Counter(map(f, ok)))
    out = {"reasons": len(rows), "classes": {k: sum(r["class"] == k for r in rows) for k in KINDS}, "cases with a documented reason": len({r["case"] for r in ok}), "documented by input": count(lambda r: r["input"]),
           "documented by quarters covered": count(lambda r: r["quarters"]), "documented in reports issued after December": sum(r["issued"] > f"{r['case'][-4:]}-12" for r in ok),
           "employment documents that name a rate": sum(r["input"] == "employment" and not people(r) for r in ok),
           "documented cases by December": len({r["case"] for r in ok if r["issued"] <= f"{r['case'][-4:]}-12"}), "documented cases of 2024": len({r["case"] for r in ok if r["case"].endswith("2024")}),
           "share of the weight": {c: float(np.mean([sum(abs(r["part"]) * (r["class"] == c) for r in rows[i:i + 6]) / sum(abs(r["part"]) for r in rows[i:i + 6]) for i in range(0, len(rows), 6)])) for c in KINDS}, "gains": res}
    assert sum(out["classes"].values()) == len(rows)
    (HERE / "observed.json").write_text(json.dumps(out | {"rows": rows}, indent=0, ensure_ascii=False))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
