"""The autumn reports read again for the inputs that were added to the forecaster: five of the labour market (rule L146 of the task log) GDP growth and inflation (L308), and expectations, vacancies and institutions (L348), each rule fixed before reading.

PYTHONPATH=../../../src python asked.py read WORK MODEL WORKERS [SET]     appends to SET_MODEL.jsonl; a run can resume
PYTHONPATH=../../../src python asked.py score WORK [SET]                  writes SET.json; SET is asked (default), asked_growth or asked_outlook

Packets, readers, prompt and checks are those of autumn_reading.py; only the indicators change, and the question on events is left out."""
import itertools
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
GROWTH = {"output": "the growth rate of GDP: rise if growth speeds up, or if output stops falling and grows; fall if growth slows down, or if output stops growing and falls. How much GDP grew or fell in one period, without a comparison with an earlier one, is not_stated",
          "prices": "the inflation rate of consumer prices: rise if inflation speeds up; fall if inflation slows down, even if prices keep rising. A rate of inflation for one period, without a comparison with an earlier one, is not_stated"}
OUTLOOK = {"expected growth": "the economic growth that is expected for the coming year, as an outlook that changes: rise if the report says that the outlook improved or that a growth forecast was revised up from an earlier one; fall if the outlook worsened or a forecast was revised down. The revision is the movement, and it has already happened. A forecast without a comparison with an earlier forecast, or growth in one year compared with another year, is not_stated",
           "sentiment": "economic sentiment or confidence, of consumers or of firms: rise if it improves, fall if it worsens",
           "vacancies": "open job vacancies or the vacancy rate, or job advertisements: rise if there are more, fall if there are fewer. Labour shortages alone do not count",
           "protection": "the strictness of employment protection in the law, for dismissals or for temporary contracts: rise if a reform makes it stricter, fall if a reform makes it more flexible",
           "union density": "the share of workers who belong to a trade union: rise or fall of that share",
           "self-employment": "the share of self-employed or own-account workers in employment: rise if their share grows, fall if it shrinks. If the report only gives their number, take the movement of the number"}
SETS = {"asked": MEANING, "asked_growth": GROWTH, "asked_outlook": OUTLOOK, "second_outlook": OUTLOOK}  # second_outlook: WORK holds the second documents
V, STABLE = list(MEANING), {"adult": .3, "composition": .3, "job loss": .1, "job finding": .8, "inactivity": .9, "output": 1.3, "prices": .8,
                            "expected growth": .3, "sentiment": 2.3, "vacancies": .1, "protection": .02, "union density": .3, "self-employment": .2}


def moved(x, v):
    return "unknown" if np.isnan(x) else "stable" if abs(x) <= STABLE[v] else "rise" if x > 0 else "fall"


def classes(case, answers, word, V=V):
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


def score(work, name="asked"):
    import full as fu

    V = list(SETS[name])
    cases = {c["id"]: c for c in json.loads((work / "autumn_packets.json").read_text())}
    raw = {r: {x["id"]: x["answer"] for x in map(json.loads, (HERE / f"{name}_{r}.jsonl").read_text().splitlines())} for r in ar.READERS}
    d = fu.ip.data("D")
    idx = fu.wd.load("D")["idx"]
    change, at = fu.moves(d, idx)[1], [fu.NAMES.index(v) for v in V]
    ids = [f"{d['names'][d['country'][i]]}-{int(d['end'][i]) // 4}" for i in idx]
    word = np.array([[moved(change[n, j], v) for v, j in zip(V, at)] for n in range(len(idx))])
    rows = [r for n, k in enumerate(ids) for r in classes(cases[k], [raw[m][k] for m in ar.READERS], dict(zip(V, word[n])), V)]
    co, year = d["country"][idx], d["end"][idx] // 4
    stated = np.array([r["stated"] if r["class"] in ("documented", "states another movement") else "not_stated" for r in rows]).reshape(-1, len(V))
    keep = (stated != "not_stated") & (word != "unknown")
    own, less = ob.accuracy(keep, lambda i, j, p=None: (stated[i, j] if p is None else stated[p, j]) == word[i, j], year, co)
    mean = lambda z: lambda w: np.nansum(w[:, None] * z) / (w[:, None] * ~np.isnan(z)).sum()  # noqa: E731

    def beyond(on, inputs=slice(None)):
        """Advantage over the reports of the other economies in some cases and inputs, when at least 30 statements have a peer there."""
        part = np.full(less.shape, np.nan)
        part[on] = less[on]
        part = part[:, inputs]
        n = int((~np.isnan(part)).sum())
        return hy.interval(mean(part), co, year) if n >= 30 else {"statements with a peer": n}
    out = {"cases": len(ids), "classes by input": {v: dict(Counter(r["class"] for r in rows if r["input"] == v)) for v in V},
           "statements of each reader": {m: {v: sum(ar.checked(cases[k], a[k], V)[v][0] != "not_stated" for k in ids) for v in V} for m, a in raw.items()},
           "quotes found in the text": {m: float(np.mean([ar.checked(cases[k], a[k], V)[v][0] != "not_stated" for k in ids for v in V if a[k]["variables"][v]["direction"] != "not_stated"] or [np.nan])) for m, a in raw.items()},
           "decoys with any statement": {m: sum(any(x["direction"] != "not_stated" for x in a[k]["variables"].values()) for k in cases if k.startswith("decoy") and k in a) for m, a in raw.items()},
           "observed statements": int(keep.sum()), "right": float(own[keep].mean()) if keep.any() else None,
           "own minus others": beyond(slice(None))} | {"own minus others, " + k: beyond(v) for k, v in (("2022-2025", year >= 2022), ("issued by December", np.array([cases[k]["issued"] <= f"{k[-4:]}-12" for k in ids])))}
    out["own minus others by input"] = {v: beyond(slice(None), [j]) for j, v in enumerate(V)}
    said = {m: [ar.checked(cases[k], a[k], V)[v][0] for k in ids for v in V] for m, a in raw.items()}
    out["kappa of the direction"] = {f"{a} / {b}": ar.kappa(said[a], said[b]) for a, b in itertools.combinations(said, 2)}
    (HERE / f"{name}.json").write_text(json.dumps(out | {"rows": rows}, indent=0, ensure_ascii=False))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "read":
        name = (sys.argv[5:] or ["asked"])[0]
        ar.read(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), name, meaning=SETS[name], events=False)
    else:
        score(Path(sys.argv[2]), *sys.argv[3:])
