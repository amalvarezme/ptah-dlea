"""Reconstruct the v04 diagnostics from the frozen synthetic v03 development pilot."""

import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from FG_TPL.encoders import visible_normalize
from FG_TPL.simulation import simulate_panel
from FG_TPL.windows import regular_starts
from FG_TPL_Benchmark import regularization as reg


ROOT = Path(__file__).resolve().parents[2]
PRODUCT = ROOT / "FG-TPL"
SOURCE = PRODUCT / "Benchmarks/regularization-v03/seed-1701"
PROTOCOL = ROOT.parents[1] / "experiments/experiments-reliable-unemployment-analogies-and-four-quarter-corrections-v04.md"
METRICS = ("geometric", "robust", "raw_mse", "raw_mae")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def context(width, split, design):
    """Recover raw dates and seasonal offsets; require exact agreement with v03."""
    x, spans = reg.development(width, split)
    check(reg._identity(x, spans) == design[split], "development data drift")
    raw, seasons, keys = [], [], []
    for family, replica, lo, hi in spans:
        check(replica not in reg.RESERVED and len(keys) == lo, "split mismatch")
        panel = simulate_panel(family, seed=2711, role="development", replicate=replica,
                               countries=8, quarters=48)
        first = int(panel.quarters[0])
        for country in range(8):
            for start in regular_starts(first, int(panel.quarters[-1]), width):
                t = start - first
                span = slice(t - 8, t + width)
                if t < 8 or not panel.observed[country, span].all() or panel.breaks[country, span].any():
                    continue
                prior = panel.values[country, t-8:t].reshape(2, 4).mean(0)
                seasonal = np.tile(prior - prior.mean(), width // 4)
                u = panel.values[country, t:t+width]
                adjusted = u - seasonal
                if np.linalg.norm(adjusted - adjusted.mean()) <= 1e-8:
                    continue
                raw.append(u)
                seasons.append(seasonal)
                keys.append((family, replica, country, start))
        check(len(keys) == hi, "panel span mismatch")
    raw, seasons = np.stack(raw), np.stack(seasons)
    check(np.array_equal((raw - seasons).astype("float32"), x.numpy()), "seasonal mismatch")
    return x, raw, seasons, keys


def threshold(raw, keys):
    edges = {(f, p, c, t + j) for f, p, c, t in keys for j in range(1, raw.shape[1])}
    delta = np.diff(raw, axis=1)
    check(len(edges) == delta.size, "duplicate training transition")
    return float(np.quantile(np.abs(delta), .95, method="linear"))


def panel_mean(keys, values):
    """Average supported items within panel, panels within family, then families."""
    panels, families = defaultdict(list), defaultdict(list)
    for key, value in zip(keys, values, strict=True):
        panels[key[:2]].append(value)
    for (family, _), items in panels.items():
        families[family].append(np.mean(items, axis=0))
    if not families:
        return None
    return np.mean([np.mean(items, axis=0) for items in families.values()], axis=0)


def level_scores(error, hidden, base, floor):
    """Return [window, mask, metric] with both denominators on identical errors."""
    squares = np.where(hidden, error ** 2, 0.).sum(2) / hidden.sum(1)
    absolute = np.where(hidden, np.abs(error), 0.).sum(2) / hidden.sum(1)
    return np.stack([squares / base**2, squares / np.maximum(base, floor)**2,
                     squares, absolute], axis=2)


def tail_share(loss):
    n = int(np.ceil(.01 * len(loss)))
    return np.sort(loss)[-n:].sum() / loss.sum() if loss.sum() else None


def changes(raw, restored, hidden, cutoff):
    """Collapse multiple affected masks to one row per abrupt transition."""
    actual = np.diff(raw, axis=1)
    predicted = np.diff(restored, axis=2)
    affected = hidden[:, :-1] | hidden[:, 1:]
    for i, j in zip(*np.nonzero((np.abs(actual) >= cutoff) & (actual != 0))):
        y = predicted[i, affected[:, j], j]
        d = actual[i, j]
        yield i, j+1, d, len(y), np.abs(y-d).mean(), (np.sign(y) == np.sign(d)).mean()


def predictions(cell, width, floor, x, masks, checkpoint):
    if checkpoint is None:
        return torch.zeros((len(x), len(masks), width))
    kind, _, _, arm = cell.split("-")
    model, _ = reg.components(kind, width, 1701, arm, floor)
    with np.load(checkpoint, allow_pickle=False) as weights:
        model.load_state_dict({k: torch.from_numpy(weights[k]) for k in weights.files})
    model.eval().requires_grad_(False)
    return torch.stack([model(x, mask) for mask in masks], dim=1)


def verify_old(cell, scores, archive):
    cell_id = list(archive["cells"]).index(cell)
    pick = archive["cell_index"] == cell_id
    i, j = archive["window"][pick], archive["mask_start"][pick]
    check(len(set(zip(i, j))) == len(i) == scores.shape[0]*scores.shape[1], "view keys")
    np.testing.assert_array_equal(scores[i, j][:, [0, 2, 3]], archive["scores"][pick],
                                  err_msg=cell)


def summarize_changes(cell, width, keys, events, cutoff, ledger):
    summary = []
    for label, sign in (("rise", 1), ("fall", -1)):
        subset = [row for row in events if np.sign(row[2]) == sign]
        selected = [keys[row[0]] for row in subset]
        for i, j, actual, n, mae, correct in subset:
            f, p, c, start = keys[i]
            ledger.append(dict(cell=cell, direction=label, window=i, family=f, replica=p,
                               economy=c, end_quarter=start+j, change_pp=actual,
                               applicable_masks=n, change_mae_pp=mae, direction_agreement=correct))
        scores = panel_mean(selected, [row[-2:] for row in subset])
        summary.append(dict(cell=cell, width=width, direction=label, cutoff_pp=cutoff,
                            panels=len({k[:2] for k in selected}), transitions=len(subset),
                            change_mae_pp=None if scores is None else scores[0],
                            direction_agreement=None if scores is None else scores[1]))
    return summary


def replay_width(w, design, checkpoints, old, out, levels, jumps, ledger):
    train, training_raw, _, training_keys = context(w, "train", design)
    floor = reg.floor_from_training(train)
    check(floor == design["floor"], "training floor changed")
    cutoff = threshold(training_raw, training_keys)
    x, raw, seasonal, keys = context(w, "validation", design)
    masks = list(reg.masks(x))
    hidden = np.stack([~v[0].numpy() for v in masks])
    _, means, scales = zip(*(visible_normalize(x, v) for v in masks))
    mu = torch.stack(means, 1)
    b = torch.stack(scales, 1)
    base = b.numpy()[:, :, 0].astype(float)
    ids = [f"mean-w{w}"] + [name for name in checkpoints if f"-w{w}-" in name]
    check(len(ids) == 15, "incomplete width")
    reconstructed, native = [], []
    for name in ids:
        arm = name.split("-")[-1] if name in checkpoints else "R0"
        y = predictions(name, w, floor, x, masks, checkpoints.get(name))
        d = b.clamp_min(reg.VARIANTS[arm].scale_floor(floor))
        # Retain the v03 float32 residual before lifting it to raw percent.
        error = (y*d - (x[:, None, :] - mu)).numpy().astype(float)
        restored = raw[:, None, :] + np.where(hidden, error, 0.)
        inverse = seasonal[:, None, :] + mu.numpy() + y.numpy()*d.numpy()
        np.testing.assert_allclose(restored[:, hidden], inverse[:, hidden], rtol=1e-6, atol=2e-6)
        scores = level_scores(error, hidden, base, floor)
        # Reproduce the registered float32 operations exactly after checking
        # the independent double-precision calculation. Do not rerank on roundoff.
        original = [reg.common_scores(arm, y[:, j], x, mask, floor)
                    for j, mask in enumerate(masks)]
        for index, metric in ((0, "mse"), (2, "raw_mse"), (3, "raw_mae")):
            exact = torch.stack([item[metric] for item in original], dim=1).numpy()
            np.testing.assert_allclose(scores[:, :, index], exact, rtol=2e-6, atol=1e-10)
            scores[:, :, index] = exact
        scores[:, :, 1] = scores[:, :, 0] * (base / np.maximum(base, floor))**2
        verify_old(name, scores, old)
        check(np.isfinite(scores).all() and (scores[:,:,1] <= scores[:,:,0]).all(), "score identity")
        pooled = scores.mean(1)
        levels.append(dict(cell=name, width=w, panels=len({k[:2] for k in keys}),
                           **dict(zip(METRICS, panel_mean(keys, pooled))),
                           floor=floor, floor_share=(base < floor).mean(),
                           geometric_tail=tail_share(pooled[:, 0]), robust_tail=tail_share(pooled[:, 1])))
        events = list(changes(raw, restored, hidden, cutoff))
        jumps.extend(summarize_changes(name, w, keys, events, cutoff, ledger))
        reconstructed.append(restored)
        native.append(d.numpy()[:, :, 0])
    with (out / f"views-w{w}.npz").open("xb") as stream:
        np.savez_compressed(stream, cells=np.array(ids), keys=np.array(keys), raw=raw,
                            seasonal=seasonal, hidden=hidden, visible_mean=mu.numpy()[:, :, 0],
                            base_scale=base, robust_scale=np.maximum(base, floor),
                            native_scale=np.stack(native), restored=np.stack(reconstructed))


def contrasts(levels):
    ref = {d["cell"].rsplit("-", 1)[0]: d for d in levels if d["cell"].endswith("-R0")}
    for row in levels:
        if row["cell"].startswith("mean-"):
            continue
        baseline = ref[row["cell"].rsplit("-", 1)[0]]
        delta = {key: row[key]-baseline[key] for key in METRICS}
        signs = {np.sign(d) for d in delta.values()}
        yield dict(cell=row["cell"], **delta, reversal=(-1 in signs and 1 in signs),
                   ties=";".join(k for k, d in delta.items() if d == 0))


@torch.inference_mode()
def replay(out):
    check(not out.exists(), "destination already exists")
    check(sha(PROTOCOL) == "d642bd6cc916da12c1159c39be1cc0de2a83c2823f5bdbf05ca9f430af46c9d7", "protocol drift")
    check(sha(SOURCE / "run.json") == "5bc2d294ced718a47c2f7d0de5457cdb0362538b39790fa17a06d4f24fbf22fc", "run drift")
    run = json.loads((SOURCE / "run.json").read_text())
    check(all(sha(ROOT / f) == v for f, v in run["source_sha256"].items()), "source drift")
    spec = PRODUCT / "Design/regularization.json"
    check(sha(spec) == run["design_sha256"], "design drift")
    check(sha(SOURCE / "summary.csv") == run["summary_sha256"], "summary drift")
    design = json.loads(spec.read_text())
    check(set(reg.RESERVED).isdisjoint(set(reg.TRAIN) | set(reg.VALIDATION)), "reserved split")
    checkpoints = {}
    for row in read_csv(SOURCE / "summary.csv"):
        path = ROOT / run["checkpoint_dir"] / (row["cell"] + ".npz")
        check(sha(path) == row["checkpoint_sha256"], "checkpoint drift")
        checkpoints[row["cell"]] = path
    expected = {c for part in ("primary", "sensitivity") for c in design[part] if "-s1701-" in c}
    check(set(checkpoints) == expected and len(expected) == 28, "cell mismatch")
    archive = SOURCE / "validation-views.npz"
    check(sha(archive) == "df73c601802be880f84ad5545fe29198c73fe9d506a73f2c7edbdc2c458857d0", "view drift")
    with np.load(archive, allow_pickle=False) as source:
        old = {key: source[key] for key in source.files}
    out.mkdir()
    levels, jumps, ledger = [], [], []
    for w in (4, 8):
        replay_width(w, design["inputs"][f"W{w}"], checkpoints, old, out, levels, jumps, ledger)
    write_csv(out / "three-axis.csv", levels)
    write_csv(out / "contrasts.csv", list(contrasts(levels)))
    write_csv(out / "abrupt-changes.csv", jumps)
    write_csv(out / "transitions.csv", ledger)
    record = dict(scope="frozen synthetic validation only", seed=1701, protocol_sha256=sha(PROTOCOL),
                  source_run_sha256=sha(SOURCE / "run.json"), replay_sha256=sha(Path(__file__)),
                  checkpoints=len(checkpoints), views=len(old["scores"]), training=False,
                  reserved_panels_accessed=False, outputs={f.name: sha(f) for f in sorted(out.iterdir())})
    (out / "manifest.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New directory under an existing parent")
    replay(parser.parse_args().destination)
