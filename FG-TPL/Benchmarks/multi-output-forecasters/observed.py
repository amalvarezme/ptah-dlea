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
SIX = len(V)  # the inputs that these readers were asked about
WEAK = {  # quotes named by the reviews of r15 and r16 that do not show the movement of the input, or barely; they stay in the record with this note
    ("PER-2021", "employment"): "compares with 2019", ("ITA-2011", "youth"): "a level", ("URY-2023", "participation"): "compares with the years before the pandemic", ("COL-2010", "employment"): "cut before its figure",
    ("PRT-2017", "long_term"): "speaks of a rate, the input is a share", ("CYP-2018", "long_term"): "speaks of a rate, the input is a share",
    ("PRT-2010", "long_term"): "a level", ("URY-2021", "employment"): "compares with February 2020", ("URY-2023", "employment"): "a level", ("CHL-2019", "participation"): "speaks of the supply of workers from immigration",
    ("CZE-2013", "employment"): "speaks of part-time work", ("DEU-2024", "employment"): "says in passing that growth flattened"}
RATE = re.compile(r"employment rate|tasa de (?:empleo|ocupaci)|taxa de|occupation rate", re.I)
KINDS = ("documented", "states another movement", "only an estimate for the year", "only a row of a table", "estimate or table that states another", "another period", "not stated", "no data")


def observed(case, answer, names=V):
    """The statements of one reader that are sentences about an observed movement."""
    out = ar.checked(case, answer, names)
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


def accuracy(keep, right, year, co, group=None):
    """Each statement of a report about the last year: whether it is right for its own economy, less the share right for it among the statements on the same input of the other economies of its year (and group).

    Matrices of cases by inputs, empty where the report, or every other one, says nothing."""
    own, less = np.where(keep, right(np.arange(len(co)), slice(None)), np.nan).astype(float), np.full(keep.shape, np.nan)
    for i, j in zip(*np.nonzero(keep)):
        p = np.flatnonzero((year == year[i]) & (co != co[i]) & keep[:, j] & (True if group is None else group == group[i]))
        if len(p):
            less[i, j] = own[i, j] - right(i, j, p).mean()
    return own, less


def against(reads, word, year, co, parts):
    """Right statements less the right guesses of a rival without reports: the commonest movement of the input in the data of the other economies of the year."""
    said, n = (np.array([[x[v][k] for v in V] for x in reads]) for k in (0, 1))
    keep, guess = (said != "not_stated") & (n >= 2) & (word != "unknown"), np.empty(word.shape, word.dtype)
    for i, j in zip(*np.nonzero(keep)):
        k, c = np.unique(word[(year == year[i]) & (co != co[i]) & (word[:, j] != "unknown"), j], return_counts=True)
        guess[i, j] = k[c.argmax()]
    a, b, z = ((x * keep).sum(1).astype(float) for x in (said == word, guess == word, keep))
    ratio = lambda x, m: (lambda i: {"value": i["value"], "both": i["both"]})(hy.interval(lambda w: (w @ x[m]) / (w @ z[m]), co[m], year[m]))  # noqa: E731
    return {k: {"right, rival": ratio(b, m), "report minus rival": ratio(a - b, m)} for k, m in parts.items()}


def yearly(reads, word, d, idx):
    """Statements that cover three quarters, where the yearly means and the two third quarters move in different ways: how many follow each."""
    x, col = d["x"][:, -1], [cm.CHANNELS.index(g[0]) for g in cm.GROUPS.values()]
    at = {(c, t): v for c, t, v in zip(d["country"], d["end"], x[:, col])}
    n = Counter()
    for k, i in enumerate(idx):
        c, y = d["country"][i], d["end"][i] // 4
        rows = [at.get((c, 4 * (y - 1) + h), np.full(len(V), np.nan)) for h in range(8)]
        change = np.mean(rows[4:], 0) - np.mean(rows[:4], 0)
        for j, v in enumerate(V):
            said, quarters, _ = reads[k][v]
            if said == "not_stated" or quarters != 3 or np.isnan(change[j]) or word[k, j] == "unknown":
                continue
            mean = "rise" if change[j] > .3 else "fall" if change[j] < -.3 else "stable"
            n["statements"] += 1
            if mean != word[k, j]:
                n["with the two apart"] += 1
                n["follow the yearly means"] += said == mean
                n["follow the third quarters"] += said == word[k, j]
    return dict(n)


def years(gain, seen):
    """Years of origins that a test needs for an interval above zero in eight of ten cases, if the gain is this one and the width falls with the root of the years."""
    se = (gain["both"][1] - gain["both"][0]) / 3.92
    return float(seen * (2.8 * se / gain["value"]) ** 2)


def main(work):
    data = {c["id"]: c for c in json.loads((work / "autumn_packets.json").read_text())}
    raw = [{x["id"]: x["answer"] for x in map(json.loads, (HERE / f"autumn_{r}.jsonl").read_text().splitlines())} for r in ar.READERS]
    rows = json.loads((HERE / "autumn_record.json").read_text())["rows"]
    d, q = cm.load(), qr.load()
    idx = q["idx"]
    co, year, region, change = d["country"][idx], d["end"][idx] // 4, d["region"][idx], qr.moves(d, idx)[1]
    ids = [f"{d['names'][c]}-{y}" for c, y in zip(co, year)]
    assert ids == [r["case"] for r in rows[::SIX]]
    alone = [[observed(data[k], a[k]) for k in ids] for a in raw]
    most = [ar.majority(r) for r in zip(*alone)]
    e = ex.load(("trees", "timexer"))
    word = e["word"][np.isin(e["idx"], idx)]
    word = np.where(word == "not_stated", "unknown", word)  # an input without data: no statement on it can be right or wrong

    for n, r in enumerate(rows):
        k, v = divmod(n, SIX)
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
    # after the review of r16: how often a report states an observed movement of the last year, and how often that movement is the one of the data
    parts = {"all": source != "", **{k: source == k for k in np.unique(source)}}
    cuts = {f"{k}{t}": m & c for k, m in parts.items() for t, c in (("", source != ""), (", by December", december), (", after December", ~december), (", 2008-2016", year <= 2016), (", 2017-2025", year > 2016), (", 2022-2025", year > 2021), (", 2022-2025, by December", (year > 2021) & december)) if (m & c).any()}

    def truth(reads, word=word, cuts=cuts):
        said, n = (np.array([[x[v][k] for v in V] for x in reads]) for k in (0, 1))
        keep = (said != "not_stated") & (n >= 2) & (word != "unknown")
        right = lambda i, j, p=None: said[i, j] == word[i, j] if p is None else said[p, j] == word[i, j]  # noqa: E731
        ratio = lambda z, m: (lambda a, b: (lambda i: {"value": i["value"], "both": i["both"]})(hy.interval(lambda w: (w @ a) / (w @ b), co[m], year[m])))(np.nansum(z[m], 1), (~np.isnan(z[m])).sum(1))  # noqa: E731
        (own_, less), (_, near) = accuracy(keep, right, year, co), accuracy(keep, right, year, co, source)
        return {k: {"cases": int(m.sum()), "statements": int(keep[m].sum()), "statements for each case": float(keep[m].sum() / m.sum()), "compared": int((~np.isnan(less[m])).sum()), "compared in the same kind of source": int((~np.isnan(near[m])).sum()), "right": ratio(own_, m), "own minus others": ratio(less, m), "own minus others of the same kind of source": ratio(near, m)} for k, m in cuts.items()}

    res["share by source and date"] = {k: {"cases": int(m.sum()), "own minus others": both(more, m), "own minus others of the same kind of source": both(same, m)} for k, m in cuts.items()}
    res["statements"] = truth(most)
    wide = [{v: (r["stated"], r["quarters"], "wide") if r["quarters"] >= 2 else NONE for v, r in zip(V, rows_[SIX * k:SIX * k + SIX])} for rows_ in [json.loads((HERE / "autumn_record.json").read_text())["rows"]] for k in range(len(ids))]
    res["wider rule by source"] = {k: {"own minus others": both(read(wide)[1], m), "own minus others of the same kind of source": both(read(wide, where=source)[1], m)} for k, m in parts.items()}
    # after the review of r17: H5 by the rule fixed before reading (L70, estimates and tables count), by year, by the cut of a movement, against a rival, and the size of a new test
    res["statements, wider rule"] = truth(wide)
    res["forecaster minus no forecaster, wider rule"] = both(read(wide)[1] - read(wide, "no forecaster")[1])
    res["statements by year"] = {str(y): {k: truth(x, cuts={"": year == y})[""] for k, x in (("observed", most), ("wider rule", wide))} for y in np.unique(year)}
    at = lambda c: np.where(np.isnan(change), "unknown", np.where(change > c, "rise", np.where(change < -c, "fall", "stable")))  # noqa: E731
    assert (at(.3) == word).all()
    res["statements by the cut of a movement"] = {str(c): truth(most, at(c), {"": source != ""})[""] for c in (0, .1, .2, .3, .5, .7, 1.)}
    res["report minus the commonest movement in the data of the other economies"] = {n: against(x, word, year, co, parts) for n, x in (("observed", most), ("wider rule", wide))}
    # after the review of r18: the same by period, and H5 without the years of common shocks
    apart = {f"{k}{t}": m & c for k, m in parts.items() for t, c in ((", 2008-2016", year <= 2016), (", 2017-2025", year > 2016), (", 2022-2025", year > 2021), (", 2017-2025 without 2020-2022", (year > 2016) & ((year < 2020) | (year > 2022))))}
    res["report minus the commonest movement in the data of the other economies, by period"] = {n: against(x, word, year, co, apart) for n, x in (("observed", most), ("wider rule", wide))}
    res["statements without 2020-2022"] = {n: truth(x, cuts={k: m for k, m in apart.items() if k.endswith("2020-2022")}) for n, x in (("observed", most), ("wider rule", wide))}
    res["years of new origins for a test"] = {n: {k: years(res[g][k]["own minus others"], len(np.unique(year[cuts[k]]))) for k in ("all, 2017-2025", "all, 2022-2025")} for n, g in (("observed", "statements"), ("wider rule", "statements, wider rule"))}
    res["yearly means against third quarters, wider rule"] = yearly(wide, word, d, idx)
    ok = [r for r in rows if r["class"] == "documented"]
    for r in rows:
        if note := WEAK.get((r["case"], r["input"])):
            assert r["class"] == "documented", (r["case"], r["class"])
            r["note"] = note
    drop = lambda f: [{v: NONE if f(rows[SIX * k + j]) else x[v] for j, v in enumerate(V)} for k, x in enumerate(most)]  # noqa: E731
    people = lambda r: r["class"] in ("documented", "states another movement") and r["input"] == "employment" and not RATE.search(r["quote"].replace("unemployment", ""))  # noqa: E731
    res["without the weak quotes"], res["without employment quotes that name no rate"] = both(read(drop(lambda r: "note" in r))[1]), both(read(drop(people))[1])
    res["statements without the weak quotes"] = truth(drop(lambda r: "note" in r))["all"]
    count = lambda f: dict(Counter(map(f, ok)))
    out = {"reasons": len(rows), "classes": {k: sum(r["class"] == k for r in rows) for k in KINDS}, "cases with a documented reason": len({r["case"] for r in ok}), "documented by input": count(lambda r: r["input"]),
           "documented by quarters covered": count(lambda r: r["quarters"]), "documented in reports issued after December": sum(r["issued"] > f"{r['case'][-4:]}-12" for r in ok),
           "employment documents that name a rate": sum(r["input"] == "employment" and not people(r) for r in ok),
           "last-year weight of each input": {m: dict(zip(V, (weights[m] / weights[m].sum(1, keepdims=True)).mean(0).tolist())) for m in ("forecaster", "trees", "transformer")},
           "documented cases by December": len({r["case"] for r in ok if r["issued"] <= f"{r['case'][-4:]}-12"}), "documented cases of 2024": len({r["case"] for r in ok if r["case"].endswith("2024")}),
           "share of the weight": {c: float(np.mean([sum(abs(r["part"]) * (r["class"] == c) for r in rows[i:i + SIX]) / sum(abs(r["part"]) for r in rows[i:i + SIX]) for i in range(0, len(rows), SIX)])) for c in KINDS}, "gains": res}
    assert sum(out["classes"].values()) == len(rows)
    (HERE / "observed.json").write_text(json.dumps(out | {"rows": rows}, indent=0, ensure_ascii=False))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
