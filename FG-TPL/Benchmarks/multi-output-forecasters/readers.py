"""How many of the three readers support each documented reason: the same direction as the data, in an observed sentence whose quote is in the text.

PYTHONPATH=../../../src python readers.py WORK     WORK holds autumn_packets.json; writes readers.json"""
import json
import sys
from pathlib import Path

import autumn_reading as ar
import observed as ob

HERE = Path(__file__).resolve().parent


def support(rows, cases, raw):
    """Number of readers behind each documented reason."""
    ok = lambda r, a: ob.observed(cases[r["case"]], a[r["case"]], [r["input"]])[r["input"]][0] == r["moved"]  # noqa: E731
    return [sum(ok(r, a) for a in raw.values()) for r in rows if r["class"] == "documented"]


if __name__ == "__main__":
    cases, out = {c["id"]: c for c in json.loads((Path(sys.argv[1]) / "autumn_packets.json").read_text())}, {}
    for name, file in (("autumn", "observed.json"), ("asked", "asked.json"), ("asked_growth", "asked_growth.json"), ("asked_outlook", "asked_outlook.json")):
        raw = {m: {x["id"]: x["answer"] for x in map(json.loads, (HERE / f"{name}_{m}.jsonl").read_text().splitlines())} for m in ar.READERS}
        n = support(json.loads((HERE / file).read_text())["rows"], cases, raw)
        out[file] = {"documented": len(n), "three readers": n.count(3), "two readers": n.count(2)}
    (HERE / "readers.json").write_text(json.dumps(out, indent=1) + "\n")
    print(out)
