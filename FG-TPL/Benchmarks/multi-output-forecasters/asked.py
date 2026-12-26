"""The autumn reports read again for the five inputs that were added to the forecaster.  Rule in the task log (L146), fixed before reading.

PYTHONPATH=../../../src python asked.py read WORK MODEL WORKERS     appends to asked_MODEL.jsonl; a run can resume
PYTHONPATH=../../../src python asked.py score WORK                  writes asked.json

Packets, readers, prompt and checks are those of autumn_reading.py; only the indicators change, and the question on events is left out."""
import json
import sys
from collections import Counter
from pathlib import Path

import autumn_reading as ar
import autumn_record as rec
import hybrid as hy
import numpy as np
import observed as ob

HERE = Path(__file__).resolve().parent
MEANING = {"adult": "the unemployment rate of adults (people aged 25 and over)", "composition": "the share of the labour force, or of workers, with higher education",
           "job loss": "job losses: employed people who lose or leave their job and become unemployed (lay-offs, dismissals, redundancies)",
           "job finding": "hiring of the unemployed: unemployed people who find a job (open vacancies alone do not count)", "inactivity": "unemployed people who stop looking for work and leave the labour force (discouraged workers)"}
V, STABLE = list(MEANING), {"adult": .3, "composition": .3, "job loss": .1, "job finding": .8, "inactivity": .9}


def moved(x, v):
    return "unknown" if np.isnan(x) else "stable" if abs(x) <= STABLE[v] else "rise" if x > 0 else "fall"


def classes(case, answers, word):
    """One row for each input: what two readers state, how it stands beside the data, and the quote."""
    wide = [ar.checked(case, a, V) for a in answers]
    seen = [ob.observed(case, a, V) for a in answers]
    most, sentence = ar.majority(wide, names=V), ar.majority(seen, names=V)
    rows = []
    for v in V:
        row = {"case": case["id"], "input": v, "moved": word[v], "kind": most[v][2], "status": rec.status(most[v][0], most[v][1], word[v]), "document": case["document"], "issued": case["issued"]}
        row["class"] = ob.kind(row, *sentence[v][:2])
        said, reads = (sentence, seen) if row["class"] in ("documented", "states another movement") else (most, wide)
        rows.append(row | {"stated": said[v][0], "quarters": said[v][1], "quote": rec.quoted(case, answers, reads, v, said[v]) if said[v][0] != "not_stated" else ""})
    return rows


def score(work):
    import full as fu

    cases = {c["id"]: c for c in json.loads((work / "autumn_packets.json").read_text())}
    raw = {r: {x["id"]: x["answer"] for x in map(json.loads, (HERE / f"asked_{r}.jsonl").read_text().splitlines())} for r in ar.READERS}
    d = fu.ip.data("D")
    idx = fu.wd.load("D")["idx"]
    change, at = fu.moves(d, idx)[1], [fu.NAMES.index(v) for v in V]
    ids = [f"{d['names'][d['country'][i]]}-{int(d['end'][i]) // 4}" for i in idx]
    word = np.array([[moved(change[n, j], v) for v, j in zip(V, at)] for n in range(len(idx))])
    rows = [r for n, k in enumerate(ids) for r in classes(cases[k], [raw[m][k] for m in ar.READERS], dict(zip(V, word[n])))]
    co, year = d["country"][idx], d["end"][idx] // 4
    stated = np.array([r["stated"] if r["class"] in ("documented", "states another movement") else "not_stated" for r in rows]).reshape(-1, len(V))
    keep = (stated != "not_stated") & (word != "unknown")
    own, less = ob.accuracy(keep, lambda i, j, p=None: (stated[i, j] if p is None else stated[p, j]) == word[i, j], year, co)
    mean = lambda z: lambda w: np.nansum(w[:, None] * z) / (w[:, None] * ~np.isnan(z)).sum()  # noqa: E731
    out = {"cases": len(ids), "classes by input": {v: dict(Counter(r["class"] for r in rows if r["input"] == v)) for v in V},
           "statements of each reader": {m: {v: sum(ar.checked(cases[k], a[k], V)[v][0] != "not_stated" for k in ids) for v in V} for m, a in raw.items()},
           "quotes found in the text": {m: float(np.mean([ar.checked(cases[k], a[k], V)[v][0] != "not_stated" for k in ids for v in V if a[k]["variables"][v]["direction"] != "not_stated"] or [np.nan])) for m, a in raw.items()},
           "decoys with any statement": {m: sum(any(x["direction"] != "not_stated" for x in a[k]["variables"].values()) for k in cases if k.startswith("decoy") and k in a) for m, a in raw.items()},
           "observed statements": int(keep.sum()), "right": float(own[keep].mean()) if keep.any() else None,
           "own minus others": hy.interval(mean(less), co, year) if (~np.isnan(less)).sum() >= 30 else {"statements with a peer": int((~np.isnan(less)).sum())}}
    (HERE / "asked.json").write_text(json.dumps(out | {"rows": rows}, indent=0, ensure_ascii=False))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "read":
        ar.read(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), "asked", meaning=MEANING, events=False)
    else:
        score(Path(sys.argv[2]))
