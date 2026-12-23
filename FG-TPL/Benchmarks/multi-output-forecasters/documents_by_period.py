"""The documented reasons when a quote has to describe the period of the reason (L67).  Labels: quote_periods.json, one annotator, made from the quotes alone.

PYTHONPATH=../../../src python documents_by_period.py     writes documents_by_period.json"""
import json
from pathlib import Path

import common as cm
import explain as ex
import hybrid as hy
import numpy as np
import quarters_read as qr

HERE, V = Path(__file__).resolve().parent, list(cm.GROUPS)


def cases():
    """Weights and words of the last-year parts four quarters ahead, what the reports state, and the quarters of the reason that each quote covers."""
    d, q = cm.load(), qr.load()
    e = ex.load(("trees", "timexer"))
    m = np.isin(e["idx"], q["idx"])
    e = {k: v[m] for k, v in e.items()}
    part, change = np.abs(qr.value(q)[:, :, 1, 3]), qr.moves(d, q["idx"])[1]
    free, label, out = np.nan_to_num(np.abs(change / np.nanstd(change, 0))), {(x["case"], x["input"]): x for x in json.loads((HERE / "quote_periods.json").read_text())}, {}
    for name, reader in (("recent", "both"), ("historical", "claude-opus-5-6")):
        k, said = ex.with_reports(e, e["phi"][..., 3], name, reader)[:2]
        ids = [f"{a}-{b}" for a, b in zip(e["country"][k], e["year"][k])]
        get = lambda f: np.array([[f(label[c, v]) if (c, v) in label else 0 for v in V] for c in ids], float)
        out[name] = {"said": np.array(said, str), "word": e["word"][k], "year": e["year"][k], "co": d["country"][q["idx"][k]], "part": part[k], "free": free[k],
                     "strict": get(lambda x: x["quarters"] if x["quarters"] not in ("o", "x") else 0), "open": get(lambda x: x["if_open_read_from_the_date"]),
                     "late": get(lambda x: x["published"] is None or int(x["published"][:4]) * 12 + int(x["published"][5:]) > int(x["case"][-4:]) * 12 + 9)}
    out["together"] = {k: np.concatenate([out["recent"][k], out["historical"][k]]) for k in out["recent"]}
    return out


def share(c, keep, weight, js):
    """Documented share of the weight by own quotes, and own minus the mean of the other economies of the year."""
    a = c[weight][:, js] / np.maximum(c[weight][:, js].sum(1, keepdims=True), 1e-12)
    said, says, word = c["said"][:, js], (np.isin(c["said"], ("rise", "fall", "stable")) & keep)[:, js], c["word"][:, js]
    own = (a * (says & (said == word))).sum(1)
    other = np.array([np.mean([(a[i] * (says[o] & (said[o] == word[i]))).sum() for o in np.flatnonzero((c["year"] == c["year"][i]) & (c["co"] != c["co"][i]))]) for i in range(len(own))])
    f = lambda z: hy.interval(lambda w: (w @ z) / w.sum(), c["co"], c["year"])
    return {"documented": f(own), "own minus others": f(own - other)}


if __name__ == "__main__":
    res = {}
    for name, c in cases().items():
        says = np.isin(c["said"], ("rise", "fall", "stable"))
        rules = {"any period": says, "period of the reason": c["strict"] >= 2, "three or four of its quarters": c["strict"] >= 3, "background": says & (c["strict"] < 2), "open statements read from the date": c["open"] >= 2,
                 "period of the reason, by September": (c["strict"] >= 2) & (c["late"] == 0)}
        for rule, keep in rules.items():
            keep = keep & says
            r = {"statements": int(keep.sum()), "right": float((c["said"] == c["word"])[keep].mean()), "documented reasons": int((keep & (c["said"] == c["word"])).sum()), "cases with one": int((keep & (c["said"] == c["word"])).any(1).sum())}
            for cols, js in (("all inputs", slice(None)), ("without total", slice(1, None))):
                r[cols] = share(c, keep, "part", js)
            r["no forecaster"] = share(c, keep, "free", slice(None))
            res.setdefault(name, {"cases": len(says)})[rule] = r
    (HERE / "documents_by_period.json").write_text(json.dumps(res, indent=1))
