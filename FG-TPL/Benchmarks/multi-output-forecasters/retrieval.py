"""Would a search by content find the passages that the readers quoted?  Rule in the task log (L130), fixed before computing; no model call.

retrieval.py index       the passages of every report and the questions, in the cache
                         then evidence_embed.py texts.json texts.npy, in an environment with torch and transformers
retrieval.py read        writes retrieval.json"""
import json
import re
import sys
from pathlib import Path

import autumn_reading as ar
import common as cm
import numpy as np
from FG_TPL_Benchmark import episode_causes as ec
from FG_TPL_Benchmark.evidence_rag import QUERIES

HERE, STORE, SIZE, FIRST = Path(__file__).resolve().parent, cm.CACHE / "multi-output-retrieval", 800, (1, 3, 5, 10)


def passages(text, size=SIZE):
    """Whole sentences joined up to about `size` characters; nothing is left out."""
    out, piece = [], ""
    for s in re.split(r"(?<=[.;])\s+", re.sub(r"\s+", " ", text)):
        if piece and len(piece) + len(s) > size:
            out.append(piece)
            piece = ""
        piece = f"{piece} {s}".strip()
    return [*out, piece] if piece else out


def holds(quote, texts):
    """The passages with the quote, or with its start or end when it falls in two."""
    q, t = ar.flat(quote), [ar.flat(x) for x in texts]
    whole = [i for i, x in enumerate(t) if q in x]
    return whole or [i for i, x in enumerate(t) if q[:40] in x or q[-40:] in x]


def place(score, right):
    """Place, from 1, of the first right passage in the order of `score`."""
    return int(min(np.flatnonzero(np.isin(np.argsort(-score, kind="stable"), right)))) + 1


def both(a, b):
    rank = lambda s: np.argsort(np.argsort(-s, kind="stable"), kind="stable")  # noqa: E731
    return 1 / (60 + rank(a)) + 1 / (60 + rank(b))


def chance(n, right, k):
    """Probability that k passages of n taken at random hold one of the right ones."""
    p = 1.0
    for i in range(min(k, n)):
        p *= max(n - right - i, 0) / (n - i)
    return 1 - p


def cases():
    """Reports, once each, with their economy and year; and the statements kept by the majority with their quotes."""
    packets = [p for p in json.loads((cm.CACHE / "autumn-reading/autumn_packets.json").read_text()) if not p["id"].startswith("decoy")]
    rows = [r for r in json.loads((HERE / "observed.json").read_text())["rows"] if r["class"] in ("documented", "states another movement")]
    return packets, rows


def index():
    packets, rows = cases()
    pieces = [{"case": p["id"], "issued": p["issued"], "text": t} for p in packets for t in passages(p["text"])]
    asked = [f"{QUERIES[r['input']]} {ec.NAMES[r['case'][:3]]} {r['case'][-4:]}" for r in rows]
    STORE.mkdir(exist_ok=True)
    (STORE / "pieces.json").write_text(json.dumps(pieces))
    (STORE / "texts.json").write_text(json.dumps([f"passage: {p['text']}" for p in pieces] + [f"query: {q}" for q in asked]))


def read():
    from sklearn.feature_extraction.text import TfidfVectorizer

    packets, rows = cases()
    pieces, texts, emb = json.loads((STORE / "pieces.json").read_text()), json.loads((STORE / "texts.json").read_text()), np.load(STORE / "texts.npy")
    n = len(pieces)
    body, tf = [p["text"] for p in pieces], TfidfVectorizer(sublinear_tf=True, strip_accents="unicode")
    words = tf.fit_transform(body)
    asked = [t.removeprefix("query: ") for t in texts[n:]]
    by_words, by_sense = (tf.transform(asked) @ words.T).toarray(), emb[n:] @ emb[:n].T
    case, issued = np.array([p["case"] for p in pieces]), np.array([p["issued"] for p in pieces])
    places, luck, lost, share = {}, {"report given": [], "whole index": []}, [], []
    for k, r in enumerate(rows):
        own = np.flatnonzero(case == r["case"])
        right = own[holds(r["quote"], [body[i] for i in own])]
        if not len(right):
            lost.append(f"{r['case']} {r['input']}")
            continue
        share.append(sum(len(body[i]) for i in own[np.argsort(-both(by_words[k, own], by_sense[k, own]), kind="stable")[:5]]) / sum(len(body[i]) for i in own))
        for scope, at in (("report given", own), ("whole index", np.flatnonzero(issued <= issued[own[0]]))):
            ok, a, b = np.flatnonzero(np.isin(at, right)), by_words[k, at], by_sense[k, at]
            luck[scope].append([chance(len(at), len(ok), f) for f in FIRST])
            for name, s in (("words", a), ("vectors", b), ("both", both(a, b))):
                places.setdefault(scope, {}).setdefault(name, []).append((r["input"], place(s, ok)))
    out = {"reports": len(packets), "passages": n, "passages in a report, median": float(np.median(np.unique(case, return_counts=True)[1])), "quotes": len(rows), "quotes not found in any passage": lost,
           "share of the report in its first five passages": float(np.mean(share)), "found": {}}
    for scope, q in places.items():
        out["found"][scope] = {name: {f"first {f}": float(np.mean([p <= f for _, p in v])) for f in FIRST} for name, v in q.items()} | {"chance": dict(zip((f"first {f}" for f in FIRST), np.mean(luck[scope], 0).tolist()))}
        out["found"][scope]["both, by input, first 5"] = {v: [sum(i == v and p <= 5 for i, p in q["both"]), sum(i == v for i, _ in q["both"])] for v in QUERIES if any(i == v for i, _ in q["both"])}
    out["name allowed for a pipeline that reads the first five"] = out["found"]["report given"]["both"]["first 5"] >= .9
    (HERE / "retrieval.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    index() if sys.argv[1] == "index" else read()
