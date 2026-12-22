"""Do the analogies that the gate reports share a documented economic context more often than those it refuses?

Pairs: the 255 evaluation episodes of the real panel (identity representation, gate of `forecast_gate_link`), each with its
prototype and with its three nearest historical windows of other economies in window shape.  Context: the documented origin of the
change in economic activity, read from official reports by language models of three providers (`episode_causes`, two-level prompt);
the majority of the three, each kept only with a verified quote.  It is the context of an episode, not the cause of unemployment.

Steps: pairs (fixed and committed before any label), packets, annotate, score.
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
from FG_TPL_Benchmark.confidence_controls import clustered, flag_effect

SPLIT = "disagreement"
K = 3
SEED = 2841
RULES = ("margin_stability", "conjunctive")


def key(country: str, end: int) -> str:
    return f"{country}-{int(end)}"


def nearest(ep: dict[str, Any], hist: list[dict[str, Any]], k: int = K) -> list[str]:
    d = [np.linalg.norm(h["shape"] - ep["shape"]) if h["country"] != ep["country"] else np.inf for h in hist]
    return [key(hist[j]["country"], hist[j]["end"]) for j in np.argsort(d, kind="stable")[:k] if np.isfinite(d[j])]


def build_pairs(df: pd.DataFrame) -> list[dict[str, Any]]:
    from FG_TPL_Benchmark import forecast_gate_link as fgl
    res, seen, hist, recent = fgl.capture_gate(df)
    acc = {r: fgl.decisions(res, r) for r in RULES}
    out = []
    for e in recent:
        j = int(np.argmin([np.linalg.norm(h["shape"] - seen[e["key"]]["medoid"]) for h in hist]))  # the prototype is an observed window
        out.append({"id": key(e["country"], e["end"]), "country": e["country"], "end": int(e["end"]), **{r: bool(acc[r][e["key"]]) for r in RULES},
                    "prototype": key(hist[j]["country"], hist[j]["end"]), "nearest": nearest(e, hist)})
    return out


def build_packets(pairs: list[dict[str, Any]], root: Path, n_decoy: int = 20) -> list[dict[str, Any]]:
    docs = ec.load_corpus(root)
    for c, d in ec.load_national(root, ("national", "national3")).items():
        docs[c] += d
    recent = {p["id"] for p in pairs}
    ids = sorted(recent | {i for p in pairs for i in [p["prototype"], *p["nearest"]]})
    out = []
    for i in ids:
        c, end = i[:3], int(i[4:])
        text, used = ec.packet_text(docs[c], end - 7, end, macro=True)
        out.append({"id": i, "country": c, "start": end - 7, "end": end, "period": "recent" if i in recent else "historical", "taxonomy": "v3",
                    "text": text, "documents": used, "decoy": False})
    rng, full = np.random.default_rng(SEED), [e for e in out if len(e["text"]) > 3000]
    for i in rng.choice(len(full), n_decoy, replace=False):
        e = full[int(i)]
        other = [o for o in full if o["country"] != e["country"] and o["period"] == e["period"]]
        o = other[int(rng.integers(len(other)))]
        out.append({**e, "id": f"{e['id']}-decoy", "text": o["text"], "documents": o["documents"], "decoy": True, "text_country": o["country"]})
    order = np.random.default_rng(SEED + 1).permutation(len(out))  # an interrupted run leaves a random part
    return [out[i] for i in order]


def origin(ep: dict[str, Any], a: dict[str, Any]) -> str:
    c = a["origin"]
    return c["cause"] if c["cause"] != ec.NONE and ec.verified(ep, c) else ec.NONE


def majority(ep: dict[str, Any], answers: list[dict[str, Any]]) -> str:
    c, k = Counter(origin(ep, a) for a in answers).most_common(1)[0]
    return c if k > len(answers) / 2 else SPLIT


def labelled(c: str | None) -> bool:
    return c not in (None, ec.NONE, SPLIT)


def match_share(i: str, others: list[str], lab: dict[str, str]) -> float:
    """Share of the labelled windows in `others` with the label of episode `i`; undefined without labels."""
    got = [lab[o] == lab[i] for o in others if labelled(lab.get(o))]
    return float(np.mean(got)) if got and labelled(lab.get(i)) else float("nan")


def expected_match(i: str, hist: list[str], lab: dict[str, str]) -> float:
    return match_share(i, [h for h in hist if h[:3] != i[:3]], lab)


def economy_ci(values: np.ndarray, country: np.ndarray, n_boot: int = 4999, seed: int = 1701) -> dict[str, Any]:
    """Mean over episodes; interval and two-sided p for zero from resampled economies."""
    idx = [np.flatnonzero(country == c) for c in np.unique(country)]
    rng = np.random.default_rng(seed)
    b = np.array([values[np.concatenate([idx[j] for j in rng.integers(len(idx), size=len(idx))])].mean() for _ in range(n_boot)])
    p = 2 * min((1 + (b <= 0).sum()) / (n_boot + 1), (1 + (b >= 0).sum()) / (n_boot + 1))
    return {"estimate": float(values.mean()), "ci95": [float(q) for q in np.quantile(b, [0.025, 0.975])], "p": float(min(p, 1.0))}


def contrast(pairs: list[dict[str, Any]], y: np.ndarray, rule: str, n_boot: int = 4999) -> dict[str, Any]:
    ok = np.isfinite(y)
    f, c, q = (np.array([p[k] for p in pairs])[ok] for k in (rule, "country", "end"))
    y = y[ok]
    zero = np.zeros(len(y), int)
    rng, idx, draws, within = np.random.default_rng(1701), [np.flatnonzero(c == k) for k in np.unique(c)], [], []
    for _ in range(n_boot):
        ix = np.concatenate([idx[j] for j in rng.integers(len(idx), size=len(idx))])
        if f[ix].any() and not f[ix].all():
            draws.append(y[ix][f[ix]].mean() - y[ix][~f[ix]].mean())
        b = flag_effect(y[ix], f[ix], zero[ix], q[ix])  # quarter effects only, still resampling economies
        if b is not None:
            within.append(b)
    raw = {"estimate": float(y[f].mean() - y[~f].mean()), "ci95": [float(v) for v in np.quantile(draws, [0.025, 0.975])]}
    d = np.array(within)
    quarter = {"estimate": flag_effect(y, f, zero, q), "ci95": [float(v) for v in np.quantile(d, [0.025, 0.975])],
               "p": float(min(1.0, 2 * min((1 + (d <= 0).sum()) / (len(d) + 1), (1 + (d >= 0).sum()) / (len(d) + 1)))), "n_boot": len(d)}
    return {"n_reported": int(f.sum()), "n_refused": int((~f).sum()), "reported": float(y[f].mean()), "refused": float(y[~f].mean()),
            "n_matches": float((y > 0).sum()), "raw": raw, "quarter": quarter, "controlled": clustered(y, f, c, q, n_boot=n_boot)}


def score(pairs: list[dict[str, Any]], packets: list[dict[str, Any]], answers: dict[str, dict[str, dict[str, Any]]], n_boot: int = 4999) -> dict[str, Any]:
    names, by = list(answers), {p["id"]: p for p in packets}
    ids = [i for i in by if all(i in answers[n] for n in names)]
    lab = {i: majority(by[i], [answers[n][i] for n in names]) for i in ids}
    real = [i for i in ids if not by[i]["decoy"]]
    hist, recent = [i for i in real if by[i]["period"] == "historical"], [i for i in real if by[i]["period"] == "recent"]
    rows = [[origin(by[i], answers[n][i]) for n in names] for i in real]
    found = Counter(lab[i] for i in real if labelled(lab[i]))
    cov, kap, top = sum(found.values()) / len(real), ec.fleiss(rows), max(found.values()) / sum(found.values())
    ch = {i: expected_match(i, hist, lab) for i in recent}
    quality = {"coverage": cov, "kappa": kap, "largest_label_share": top, "chance_match": float(np.nanmean(list(ch.values())))}
    gates = {"coverage_at_least_0.8": cov >= 0.8, "kappa_at_least_0.6": kap >= 0.6, "largest_at_most_0.5": top <= 0.5, "chance_at_most_0.25": quality["chance_match"] <= 0.25}
    near = np.array([match_share(p["id"], p["nearest"], lab) for p in pairs])
    proto = np.array([match_share(p["id"], [p["prototype"]], lab) for p in pairs])
    c = np.array([p["country"] for p in pairs])
    out: dict[str, Any] = {
        "n_windows": len(real), "n_recent": len(recent), "n_historical": len(hist), "quality": quality, "gates": gates, "gates_hold": all(gates.values()),
        "decoys_rejected": {n: [sum(origin(by[i], answers[n][i]) == ec.NONE for i in ids if by[i]["decoy"]), sum(by[i]["decoy"] for i in ids)] for n in names},
        "coverage_by_period": {k: float(np.mean([labelled(lab[i]) for i in v])) for k, v in (("recent", recent), ("historical", hist))},
        "pairwise_kappa": {f"{a} / {b}": ec.fleiss([[r[x], r[y]] for r in rows]) for x, a in enumerate(names) for y, b in enumerate(names) if x < y},
        "labels_by_period": {k: dict(Counter(lab[i] for i in v).most_common()) for k, v in (("recent", recent), ("historical", hist))},
        "prototype_labels": {p: lab.get(p) for p in sorted({p["prototype"] for p in pairs})},
        "undefined_by_flag": {k: [int((~np.isfinite(y[m])).sum()), int(m.sum())] for y in (near,) for k, m in (("reported", np.array([p["margin_stability"] for p in pairs])), ("refused", ~np.array([p["margin_stability"] for p in pairs])))},
        "nearest": contrast(pairs, near, "margin_stability", n_boot)}
    pc = contrast(pairs, proto, "margin_stability", n_boot) if np.isfinite(proto).any() else None
    out["prototype"] = pc if pc and pc["n_matches"] >= 10 else {"uninformative": True, "n_matches": None if pc is None else pc["n_matches"], "n_pairs": int(np.isfinite(proto).sum())}
    p = [out[k]["controlled"]["p"] for k in ("nearest", "prototype") if "controlled" in out[k] and out[k]["controlled"]["p"] is not None]
    for k in ("nearest", "prototype"):
        r = out[k].get("controlled")
        if r and r["p"] is not None:
            r["p_holm"] = float(min(1.0, r["p"] * (2 if r["p"] == min(p) else 1))) if len(p) == 2 else r["p"]
            if len(p) == 2:
                r["p_holm"] = max(r["p_holm"], min(1.0, 2 * min(p)))
    out["supported"] = bool(out["gates_hold"] and any(out[k].get("controlled") and out[k]["controlled"]["p"] is not None and out[k]["controlled"]["estimate"] > 0
                                                      and out[k]["controlled"]["p_holm"] < 0.05 for k in ("nearest", "prototype")))
    lift = near - np.array([ch.get(q["id"], np.nan) for q in pairs])
    ok = np.isfinite(lift)
    out["secondary"] = {"nearest_minus_chance": economy_ci(lift[ok], c[ok], n_boot), "nearest_match": float(np.nanmean(near)), "conjunctive": contrast(pairs, near, "conjunctive", n_boot)}
    out["labels"] = {i: lab[i] for i in sorted(real)}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("pairs", "packets", "annotate", "score"))
    ap.add_argument("--panel", type=Path, default=Path("../../.papersmith/cache/oe1-r05/ilostat/panel.csv"))
    ap.add_argument("--corpus", type=Path, default=Path("../../.papersmith/cache/oe1-r05/event-text"))
    ap.add_argument("--output-dir", type=Path, default=Path("FG-TPL/Benchmarks/analogy-context"))
    ap.add_argument("--model", help="model id for `annotate`")
    ap.add_argument("--annotators", nargs="*", default=["claude-opus-5-6", "gpt-6.3-astra", "gemini-helium-medium"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    fp, fk = a.output_dir / "pairs.json", a.corpus / "packets-analogies.json"  # packets hold third-party text and stay outside the repository
    if a.step == "pairs":
        fp.write_text(json.dumps(build_pairs(pd.read_csv(a.panel)), indent=0) + "\n")
        return 0
    pairs = json.loads(fp.read_text())
    if a.step == "packets":
        p = build_packets(pairs, a.corpus)
        fk.write_text(json.dumps(p, ensure_ascii=False, indent=1) + "\n")
        print(len(p), "packets", hashlib.sha256(fk.read_bytes()).hexdigest())
        return 0
    packets = json.loads(fk.read_text())
    if a.step == "annotate":
        ec.annotate(packets, a.output_dir / f"{a.model}.jsonl", lambda t, s: ec.ASK[a.model.split("-")[0]](t, a.model, s), "a", a.workers)
        return 0
    ans = {n: {r["id"]: r["answer"] for r in map(json.loads, (a.output_dir / f"{n}.jsonl").read_text().splitlines())} for n in a.annotators}
    out = score(pairs, packets, ans)
    (a.output_dir / "summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "labels"}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
