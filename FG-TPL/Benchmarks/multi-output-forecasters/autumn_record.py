"""The document of every last-year reason: status, quote, report, date and quarters described, by the majority of the three readers (rule L70).

PYTHONPATH=../../../src python autumn_record.py WORK     writes autumn_record.json"""
import json
import sys
from collections import Counter
from pathlib import Path

import autumn_reading as ar
import common as cm
import numpy as np
import quarters_read as qr

HERE, V, STATUS = Path(__file__).resolve().parent, ar.V, ("documented", "opposite", "stable or not", "background", "not stated", "no data")


def status(said, quarters, moved):
    """How a statement stands beside the movement in the data; `opposite` and `stable or not` are the two ways of stating otherwise."""
    if moved == "unknown":
        return "no data"
    if said == "not_stated":
        return "not stated"
    if quarters < 2:
        return "background"
    return "documented" if said == moved else "opposite" if {said, moved} == {"rise", "fall"} else "stable or not"


def quoted(case, answers, reads, v, kept):
    """Quote of the first reader that gives the majority direction, with a sentence before a piece of a table, and with the quarters nearest to the median."""
    same = [(r[v][2] == "table" or ar.block(answers[k]["variables"][v]["quote"]), abs(r[v][1] - kept[1]), k) for k, r in enumerate(reads) if r[v][0] == kept[0]]
    return answers[min(same)[2]]["variables"][v]["quote"] if same else ""


def record(work):
    data = {c["id"]: c for c in json.loads((work / "autumn_packets.json").read_text())}
    raw = [{x["id"]: x["answer"] for x in map(json.loads, (HERE / f"autumn_{r}.jsonl").read_text().splitlines())} for r in ar.READERS]
    d, q = cm.load(), qr.load()
    change, part = qr.moves(d, q["idx"])[1], qr.value(q)[:, :, 1, 3]
    rows = []
    for n, i in enumerate(q["idx"]):
        c = data[f"{d['names'][d['country'][i]]}-{int(d['end'][i]) // 4}"]
        answers = [a[c["id"]] for a in raw]
        reads = [ar.checked(c, a) for a in answers]
        most = ar.majority(reads)
        for j, v in enumerate(V):
            x = change[n, j]
            moved = "unknown" if np.isnan(x) else "rise" if x > 0.3 else "fall" if x < -0.3 else "stable"
            rows.append({"case": c["id"], "input": v, "status": status(most[v][0], most[v][1], moved), "stated": most[v][0], "quarters": most[v][1], "kind": most[v][2], "moved": moved,
                         "change": round(float(x), 2) if moved != "unknown" else None, "part": round(float(part[n, j]), 3), "document": c["document"], "issued": c["issued"], "quote": quoted(c, answers, reads, v, most[v]) if most[v][0] != "not_stated" else ""})
    return rows


if __name__ == "__main__":
    rows = record(Path(sys.argv[1]))
    n = {k: sum(r["status"] == k for r in rows) for k in STATUS}
    by = {v: dict(Counter(r["status"] for r in rows if r["input"] == v)) for v in V}
    w = np.array([abs(r["part"]) for r in rows]).reshape(-1, len(V))
    weight = dict(zip(V, (w / w.sum(1, keepdims=True)).mean(0).round(3).tolist()))
    out = {"reasons": len(rows), "status": n, "cases with a documented reason": len({r["case"] for r in rows if r["status"] == "documented"}), "by input": by, "share of the weight": weight, "rows": rows}
    (HERE / "autumn_record.json").write_text(json.dumps(out, indent=0, ensure_ascii=False))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
