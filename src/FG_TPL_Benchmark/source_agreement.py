"""Do international and national reports, read separately, document the same origin for the same window?

Pilot of the document-verified analogies.  Each window gets two packets, one per kind of source, both built only from documents dated
by the end of the window.  Three models label each packet with the unchanged two-level prompt of `episode_causes`; the label of a
source is the majority of the three, each kept only with a verified quote.  The label is the documented origin of the change in
economic activity, not the cause of unemployment.

Steps: sample, packets, annotate, score.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from FG_TPL_Benchmark import episode_causes as ec
from FG_TPL_Benchmark.analogy_context import economy_ci, labelled, majority, origin

SOURCES = ("international", "national")
SEED = 2851
N_WINDOWS = 60
MIN_CHARS, MIN_MACRO = 3000, 5
FOCUS = "COL"
WIDTH = 8
NEAR_DATE = 2
DECLARED = ("national", "national3")  # folders behind the declared sample
AMENDED = (*DECLARED, "national-bank")  # amendment-1.json
CHANGED = ("COL-8023", "COL-8062", "CHL-8061", "CHL-8099")  # windows whose national packet the amendment changed


def packet(docs: list[dict[str, Any]], start: int, end: int) -> tuple[str, list[str]]:
    """Two-level packet from documents dated in [start, end]; `packet_text` alone would admit four more quarters."""
    return ec.packet_text([d for d in docs if d["quarter"] <= end], start, end, macro=True)


def usable(text: str, country: str = "") -> bool:
    """Enough text, some of it on economic activity.  It looks at how much there is to read, not at any cause.

    Colombia needs only the length: its windows with both kinds of source enter even when the national one is a statistical bulletin."""
    return len(text) >= MIN_CHARS and (country == FOCUS or len(ec.MACRO.findall(text)) >= MIN_MACRO)


def load_sources(root: Path, national: tuple[str, ...] = AMENDED) -> dict[str, dict[str, list[dict[str, Any]]]]:
    return {"international": ec.load_corpus(root), "national": ec.load_national(root, national)}


def candidates(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Windows of the panel's evaluation rule; an economy without one in a period takes break-free windows, marked `eligible: False`."""
    wins, out = ec._extract_col_w8(df, "une15", stride=1), []
    for c in sorted(ec.NAMES):
        for period, lo, hi in (("historical", 4 * 2005 + 3, ec.Q_TR_END_PP), ("recent", ec.Q_REPLAY_START, ec.Q_REPLAY_END)):
            w = [(int(e["start"]), int(e["end"])) for e in wins if e["country"] == c and lo <= e["end"] <= hi]
            for a, b in w or ec.level_windows(df, c, lo, hi):
                out.append({"country": c, "period": period, "start": a, "end": b, "eligible": bool(w)})
    return out


def frame(df: pd.DataFrame, sources: dict[str, dict[str, list[dict[str, Any]]]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Candidates with usable text in both sources, and the count at each step."""
    every = candidates(df)
    ok = {s: [usable(packet(sources[s][w["country"]], w["start"], w["end"])[0], w["country"]) for w in every] for s in SOURCES}
    kept = [w for w, a, b in zip(every, *ok.values()) if a and b]
    n = lambda ws: {"windows": len(ws), "economies": len({w["country"] for w in ws})}  # noqa: E731
    return kept, {"candidates": n(every), **{f"usable_{s}": n([w for w, k in zip(every, ok[s]) if k]) for s in SOURCES}, "usable_both": n(kept),
                  "economies_left_out": sorted({w["country"] for w in every} - {w["country"] for w in kept})}


def disjoint(windows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Largest set of windows without a quarter in common, from the earliest on."""
    out: list[dict[str, Any]] = []
    for w in sorted(windows, key=lambda w: w["end"]):
        if not out or w["start"] > out[-1]["end"]:
            out.append(w)
    return out


def draw(windows: list[dict[str, Any]], n: int = N_WINDOWS, seed: int = SEED) -> list[dict[str, Any]]:
    """Every disjoint window of Colombia; one per period of each other economy; then one more per economy, in random order, up to `n`."""
    rng = np.random.default_rng(seed)
    out = disjoint([w for w in windows if w["country"] == FOCUS])
    free = lambda pool: [w for w in pool if all(w["country"] != o["country"] or w["start"] > o["end"] or w["end"] < o["start"] for o in out)]  # noqa: E731
    others = sorted({w["country"] for w in windows} - {FOCUS})
    for c in others:
        for period in ("historical", "recent"):
            if pool := free([w for w in windows if w["country"] == c and w["period"] == period]):
                out.append(pool[int(rng.integers(len(pool)))])
    for c in rng.permutation(others):
        if len(out) >= n:
            break
        if pool := free([w for w in windows if w["country"] == c]):
            out.append(pool[int(rng.integers(len(pool)))])
    return sorted(out, key=lambda w: (w["country"], w["end"]))


def grams(text: str) -> set[str]:
    w = ec.norm(text).split()
    return {" ".join(w[i:i + 8]) for i in range(len(w) - 7)}


def build_packets(windows: list[dict[str, Any]], sources: dict[str, dict[str, list[dict[str, Any]]]], n_decoy: int = 10, seed: int = SEED) -> list[dict[str, Any]]:
    """Two packets per window, and decoys whose text, of the same kind of source and period, is about another economy."""
    by = {}
    for w in windows:
        name = f"{w['country']}-{w['end']}"
        for s in SOURCES:
            text, used = packet(sources[s][w["country"]], w["start"], w["end"])
            by[name, s] = {**w, "id": f"{name}-{s}", "window": name, "source": s, "taxonomy": "v3", "text": text, "documents": used, "decoy": False}
        a, b = (grams(by[name, s]["text"]) for s in SOURCES)
        for s in SOURCES:
            by[name, s]["shared_text"] = len(a & b) / max(1, min(len(a), len(b)))  # one source copying the other would not be independent
    out, rng, names = list(by.values()), np.random.default_rng(seed + 1), sorted({k[0] for k in by})
    for i in rng.choice(len(names), n_decoy, replace=False):
        e = by[names[int(i)], SOURCES[0]]
        others = [k for k in names if by[k, SOURCES[0]]["country"] != e["country"] and by[k, SOURCES[0]]["period"] == e["period"]]
        k = others[int(rng.integers(len(others)))]
        for s in SOURCES:
            o = by[k, s]
            out.append({**by[names[int(i)], s], "id": f"{names[int(i)]}-{s}-decoy", "text": o["text"], "documents": o["documents"], "decoy": True, "text_country": o["country"]})
    order = np.random.default_rng(seed + 2).permutation(len(out))  # an interrupted run leaves a random part
    return [out[i] for i in order]


def kappa_ci(rows: list[list[str]], country: np.ndarray, n_boot: int, seed: int = SEED) -> list[float]:
    idx, rng = [np.flatnonzero(country == c) for c in np.unique(country)], np.random.default_rng(seed)
    v = [ec.fleiss([rows[k] for j in rng.integers(len(idx), size=len(idx)) for k in idx[j]]) for _ in range(n_boot)]
    return [float(x) for x in np.nanquantile(v, [0.025, 0.975])]


def score(packets: list[dict[str, Any]], answers: dict[str, dict[str, dict[str, Any]]], n_boot: int = 4999) -> dict[str, Any]:
    names, by = list(answers), {p["id"]: p for p in packets}
    if gone := [f"{n}: {i}" for n in names for i in by if i not in answers[n]]:
        raise ValueError(f"{len(gone)} answers are missing, for example {gone[:3]}")
    one = {n: {i: origin(by[i], answers[n][i]) for i in by} for n in names}
    lab = {i: majority(by[i], [answers[n][i] for n in names]) for i in by}
    win = {p["window"]: p for p in packets if not p["decoy"]}
    pair = {w: [lab[f"{w}-{s}"] for s in SOURCES] for w in sorted(win)}
    both = [w for w in pair if all(map(labelled, pair[w]))]
    country = np.array([win[w]["country"] for w in both])
    rows = [pair[w] for w in both]
    out: dict[str, Any] = {"n_windows": len(pair), "n_both": len(both), "joint_coverage": len(both) / len(pair),
                           "coverage": {s: float(np.mean([labelled(pair[w][k]) for w in pair])) for k, s in enumerate(SOURCES)},
                           "kappa": ec.fleiss(rows) if rows else float("nan"), "kappa_ci95": kappa_ci(rows, country, n_boot) if rows else None,
                           "same_label": float(np.mean([a == b for a, b in rows])) if rows else None}

    def own_minus_date(band: int) -> dict[str, Any] | None:
        """Agreement of a window's two sources minus that of its international label with national labels of other economies at about the same date."""
        lift, c = [], []
        for w in both:
            o = [pair[v][1] == pair[w][0] for v in both if win[v]["country"] != win[w]["country"] and abs(win[v]["end"] - win[w]["end"]) <= band]
            if o:
                lift.append((pair[w][0] == pair[w][1]) - float(np.mean(o)))
                c.append(win[w]["country"])
        return {**economy_ci(np.array(lift), np.array(c), n_boot), "n": len(lift)} if lift else None

    out["own_minus_same_date"] = date = own_minus_date(NEAR_DATE)
    out["criteria"] = {"kappa_at_least_0.6": bool(out["kappa"] >= 0.6), "joint_coverage_at_least_0.5": out["joint_coverage"] >= 0.5,
                       "own_above_same_date": bool(date and date["ci95"][0] > 0)}
    k, enough, own = out["criteria"].values()
    out["decision"] = "inconclusive" if np.isnan(out["kappa"]) else "discard" if not (k and own) else "go" if enough else "inconclusive"
    real, decoy = [i for i in by if not by[i]["decoy"]], [i for i in by if by[i]["decoy"]]
    out["secondary"] = {
        "own_minus_date_within_4": own_minus_date(4),
        "kappa_with_no_evidence_as_a_label": ec.fleiss(list(pair.values())),
        "kappa_of_models_by_source": {s: ec.fleiss([[one[n][i] for n in names] for i in real if by[i]["source"] == s]) for s in SOURCES},
        "kappa_of_sources_by_model": {n: ec.fleiss(r) if (r := [x for w in pair if ec.NONE not in (x := [one[n][f"{w}-{s}"] for s in SOURCES])]) else None for n in names},
        "same_label_by_period": {p: [sum(pair[w][0] == pair[w][1] for w in both if win[w]["period"] == p), sum(win[w]["period"] == p for w in both)] for p in ("historical", "recent")},
        "decoys_rejected": {n: [sum(one[n][i] == ec.NONE for i in decoy), len(decoy)] for n in names},
        "labels_by_source": {s: dict(Counter(pair[w][k] for w in pair).most_common()) for k, s in enumerate(SOURCES)},
        "disagreements": dict(Counter(" / ".join(r) for r in rows if r[0] != r[1]).most_common()),
        FOCUS: {w: pair[w] for w in pair if win[w]["country"] == FOCUS}}
    out["labels"] = {w: dict(zip(SOURCES, r)) for w, r in pair.items()}
    return out


def without_changed(packets: list[dict[str, Any]], answers: dict[str, dict[str, dict[str, Any]]], n_boot: int = 4999) -> dict[str, Any]:
    """Sensitivity announced in amendment-1.json: the criteria without the windows it changed.  It does not enter the decision."""
    s = score([p for p in packets if p["window"] not in CHANGED], answers, n_boot)
    return {k: s[k] for k in ("n_windows", "n_both", "joint_coverage", "kappa", "kappa_ci95", "own_minus_same_date", "criteria")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("sample", "packets", "annotate", "score"))
    ap.add_argument("--panel", type=Path, default=Path("../../.papersmith/cache/oe1-r05/ilostat/panel.csv"))
    ap.add_argument("--corpus", type=Path, default=Path("../../.papersmith/cache/oe1-r05/event-text"))
    ap.add_argument("--output-dir", type=Path, default=Path("FG-TPL/Benchmarks/source-agreement-pilot"))
    ap.add_argument("--model", help="model id for `annotate`")
    ap.add_argument("--annotators", nargs="*", default=["claude-opus-5-6", "gpt-6.3-astra", "gemini-helium-medium"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    fs, fk = a.output_dir / "sample.json", a.corpus / "packets-source-agreement.json"  # packets hold third-party text and stay outside the repository
    if a.step == "sample":
        kept, funnel = frame(pd.read_csv(a.panel), load_sources(a.corpus, DECLARED))
        w = [{**x, "window": f"{ec.quarter(x['start'])}-{ec.quarter(x['end'])}"} for x in draw(kept)]
        fs.write_text(json.dumps({"seed": SEED, "funnel": funnel, "windows": w}, indent=1) + "\n")
        print(json.dumps(funnel), len(w), "windows")
        return 0
    if a.step == "packets":
        p = build_packets(json.loads(fs.read_text())["windows"], load_sources(a.corpus))
        fk.write_text(json.dumps(p, ensure_ascii=False, indent=1) + "\n")
        print(len(p), "packets", hashlib.sha256(fk.read_bytes()).hexdigest())
        return 0
    packets = json.loads(fk.read_text())
    if a.step == "annotate":
        ec.annotate(packets, a.output_dir / f"{a.model}.jsonl", lambda t, s: ec.ASK[a.model.split("-")[0]](t, a.model, s), "a", a.workers)
        return 0
    ans = {n: {r["id"]: r["answer"] for r in map(json.loads, (a.output_dir / f"{n}.jsonl").read_text().splitlines())} for n in a.annotators}
    out = {**score(packets, ans), "without_changed_windows": without_changed(packets, ans)}
    (a.output_dir / "summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "labels"}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
