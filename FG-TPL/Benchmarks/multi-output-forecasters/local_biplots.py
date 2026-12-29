"""Local biplots of the explained cases (L382): UMAP, K-means on the layout, and one SVD biplot for each cluster, with its arrows at the centre of the cluster.

The method is that of https://doi.org/10.3390/computation13050116, with the settings of the companion study, applied to the parts of the inputs instead of their
raw values.  One map holds the last-year parts and another the parts of the levels, each with 19 values for each of the 480 cases, four quarters ahead.

PYTHONPATH=../../../src:../../../../../paper/scripts python local_biplots.py     Writes local_biplots.json, which documented_figure.py draws."""
import itertools
import json
from pathlib import Path

import numpy as np

SEEDS, COUNTS, LEADING, MIN_DIST = range(5), (3, 4, 5, 6), 3, .75
OUT = Path(__file__).with_name("local_biplots.json")


def neighbours(n):
    """Half the square root of the number of cases, rounded."""
    return max(1, int(.5 * n ** .5 + .5))


def layout(x, seed):
    import umap

    return umap.UMAP(n_neighbors=neighbours(len(x)), min_dist=MIN_DIST, random_state=seed, n_jobs=1, compatibility_layout=True).fit_transform(x).astype(float)


def clusters(z):
    """K-means on the layout, with the count of the largest mean silhouette."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    fits = {k: KMeans(k, n_init=10, random_state=0).fit_predict(z) for k in COUNTS}
    score = {k: float(silhouette_score(z, v)) for k, v in fits.items()}
    best = max(COUNTS, key=lambda k: (score[k], -k))
    return fits[best], score[best]


def biplots(x, z, label, names):
    """For each cluster: its centre, its leading inputs with their arrows, and how well each arrow is read.

    `read` is the correlation, inside the cluster, between the part of the input and the position of the case along the arrow."""
    from FG_TPL_Benchmark.real_ilostat_embedding import local_biplot

    out = []
    for c in range(label.max() + 1):
        m = label == c
        b, away = local_biplot(x[m], z[m]), z[m] - z[m].mean(0)
        top = np.argsort(-b["relevance"], kind="stable")[:LEADING]
        out.append({"cases": int(m.sum()), "centre": b["centre"].tolist(), "sum": float(x[m].sum(1).mean()), "layout_r2": float(b["layout_r2"]), "explained": float(b["explained"].sum()),
                    "mean": dict(zip(names, x[m].mean(0).round(4).tolist())),
                    "arrows": [{"input": names[j], "to": b["arrows"][j].tolist(), "relevance": float(b["relevance"][j]), "read": float(np.corrcoef(x[m][:, j], away @ b["arrows"][j])[0, 1])} for j in top]})
    return out


def study(x, names):
    from sklearn.manifold import trustworthiness
    from sklearn.metrics import adjusted_rand_score

    every = [layout(x, s) for s in SEEDS]
    label = [clusters(z) for z in every]
    order = np.argsort([x[label[0][0] == c].sum(1).mean() for c in range(label[0][0].max() + 1)])  # A lowers the forecast most
    first = np.argsort(order)[label[0][0]]
    return {"layout": every[0].round(4).tolist(), "cluster": first.tolist(), "biplots": biplots(x, every[0], first, names), "silhouette": label[0][1],
            "trustworthiness": float(trustworthiness(x, every[0], n_neighbors=neighbours(len(x)))), "counts": [int(v.max()) + 1 for v, _ in label],
            "agreement": [float(adjusted_rand_score(a[0], b[0])) for a, b in itertools.combinations(label, 2)]}


def parts():
    """Parts of the explained cases four quarters ahead, by input and piece, with the economy and the year of each case."""
    import documented_figure as df

    d, p, names = df.ip.data("D"), df.wd.load("D"), df.wd.layout("D")[0]
    order = [names.index(v) for v in df.SHOWN]
    return df.wd.marks(p)[0][:, order][..., df.H4], [str(d["names"][c]) for c in d["country"][p["idx"]]], (d["end"][p["idx"]] // 4).tolist()


if __name__ == "__main__":
    import documented_figure as df

    phi, who, year = parts()
    out = {"economy": who, "year": year, "neighbours": neighbours(len(phi)), **{k: study(phi[:, :, m], df.INPUTS) for k, m in (("last year", 1), ("level", 0))}}
    OUT.write_text(json.dumps(out) + "\n")
    for k in ("last year", "level"):
        v = out[k]
        print(k, "| silhouette", round(v["silhouette"], 2), "| trustworthiness", round(v["trustworthiness"], 2), "| counts", v["counts"], "| agreement", round(min(v["agreement"]), 2), round(max(v["agreement"]), 2))
        for c, b in zip("ABCDEF", v["biplots"]):
            now = [e for e, y, q in zip(who, year, v["cluster"]) if y == df.YEAR and "ABCDEF"[q] == c]
            top = sorted(b["mean"].items(), key=lambda t: -abs(t[1]))[:4]
            print(" ", c, b["cases"], "sum", round(b["sum"], 2), "r2", round(b["layout_r2"], 2), "explained", round(b["explained"], 2), [(a["input"], round(a["relevance"], 2), round(a["read"], 2)) for a in b["arrows"]], "mean", top, now)
