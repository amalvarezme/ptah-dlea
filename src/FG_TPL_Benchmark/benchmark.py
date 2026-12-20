"""Read-only plan by default; the explicit Python fixture has no optimizer."""
import argparse
import hashlib
import json
from pathlib import Path

from FG_TPL import __implementation__
from FG_TPL.panel import PANEL_V01, load_inventory
from FG_TPL.simulation import KINDS
from . import __benchmark__

PROPOSAL = "d1c445890ac7c81b9372dea70c9c312efb0942857e68a3ffe3821e3d0d734afc"
PROTOCOL = "b8aadd1b082bad4f517e9acd230f86e6d523e151c13481f20e64f16a698050f7"


def run(*, inventory=None):
    """Declare exactly one development split and seed. Inventory never admits a fit."""
    plan = {
        "mode": "plan", "training": False, "verdict": "not_evaluated",
        **__implementation__["revision"],
        "sha256": {"proposal": PROPOSAL, "experiments": PROTOCOL,
                   "inventory": PANEL_V01.panel_sha256, "folds": PANEL_V01.splits_sha256},
        "seeds": {"fit": 1701, "simulation": 2711, "edits": 3711, "inference": 4711},
        "caps_minutes": {"E0": 2, "E1": 2, "E2": 3, "E3": 4},
        "encoders": ["identity", "esn", "conv", "transformer"],
        "windows": [8, 4], "primary": "conv", "mechanisms": list(KINDS),
        "arms": list(__benchmark__["arms"]), "split": "engineering-only:0",
        "real_admission": False, "fit_admission": False,
    }
    if inventory is not None:
        root = Path(inventory)
        for directory, name in (("proposals", "proposal"), ("experiments", "experiments")):
            digest = hashlib.sha256((root / directory / plan[name]).read_bytes()).hexdigest()
            if digest != plan["sha256"][name]:
                raise ValueError(f"{name} revision mismatch")
        panel = load_inventory(root)
        plan["inventory"] = {"status": panel.status, "rows": len(panel.rows),
                             "folds": len(panel.folds), "strata": len(set(panel.strata.values()))}
    return plan


def fixture(*, execute=False):
    """Optional future wiring probe. No fitting, selection, measured risk or disk output."""
    if execute is not True:
        raise PermissionError("generation requires explicit execution")
    import numpy as np
    import torch

    from FG_TPL.encoders import build_encoder
    from FG_TPL.interventions import EditBudget, EditScales, HistoricalWindow, historical_source
    from FG_TPL.policies import Thresholds
    from FG_TPL.simulation import simulate_panel
    from .wiring import FrozenAssignment, assess

    record = run()
    seeds = record["seeds"]
    record.update(mode="fixture", source="synthetic", replicates=1,
                  reference="first two eligible donor countries; not fitted medoids",
                  budget={"valid": 1, "attempts": 4}, probes=[])
    for kind in KINDS:
        # Reserve a distinct engineering replica even for the withheld shift stressor.
        panel = simulate_panel(kind, seed=seeds["simulation"], replicate=2**31)
        for w in record["windows"]:
            # One held country, earlier histories only. Never use planted labels.
            bank = []
            for i in range(len(panel.values) - 1):
                for start in range(0, len(panel.quarters) - 2*w + 1, w):
                    block = slice(start, start + w)
                    x = panel.values[i, block]
                    if (panel.observed[i, block].all() and not panel.breaks[i, block].any()
                            and np.isfinite(x).all() and np.ptp(x) > 1e-8):
                        bank.append((i, HistoricalWindow(tuple(x), int(panel.quarters[start]),
                                                        int(panel.quarters[start+w-1]))))
                        break
            end = slice(-w, None)
            query = panel.values[-1, end]
            entry = {"stream": list(panel.stream_key), "kind": kind, "width": w,
                     "held": len(panel.values)-1, "donors": [[i, d.start_quarter] for i, d in bank],
                     "values_sha256": hashlib.sha256(panel.values.tobytes()).hexdigest()}
            record["probes"].append(entry)
            if (len(bank) < 2 or not panel.observed[-1, end].all() or panel.breaks[-1, end].any()
                    or not np.isfinite(query).all() or np.ptp(query) <= 1e-8):
                entry["status"] = "unsupported"
                continue
            source = historical_source([d for _, d in bank], query_last_quarter=int(panel.quarters[-1]),
                                       query_start_quarter=int(panel.quarters[-w]))
            entry["status"] = "engineering_only"
            entry["models"] = {}
            for method in record["encoders"]:
                encoder = build_encoder(method, w, seed=seeds["fit"]).eval()
                visible = torch.ones((1, w), dtype=torch.bool)
                visible[:, 1:1+w//4] = False
                with torch.no_grad():
                    x = torch.tensor(query[None], dtype=torch.float32)
                    out = encoder(x, visible) if method in ("conv", "transformer") else encoder.encode(x, visible)
                    if not torch.isfinite(out).all():
                        raise ValueError("nonfinite masked forward pass")
                frozen = FrozenAssignment(encoder, [d.values for _, d in bank[:2]])
                check = assess(frozen, query, source, key=f"engineering:0:{kind}:{w}",
                               stability=None, thresholds=Thresholds(), scales=EditScales(),
                               seed=seeds["edits"], budget=EditBudget(**record["budget"]))
                entry["models"][method] = {
                    "forward_width": int(out.shape[1]), "fitted": False,
                    "native": check.native.reason, "paired": check.paired.reason,
                    "refusal": list(check.decisions["B7"].reasons),
                }
    return record


def save_fixture(path, record, *, execute=False):
    """Exclusive creation below the existing product results folder; never replace a run."""
    if execute is not True:
        raise PermissionError("record writing requires explicit execution")
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    root = Path(__file__).resolve().parents[2] / "FG-TPL" / "Results"
    if path.resolve() != root / "fixture.json":
        raise ValueError("only FG-TPL/Results/fixture.json is a fixture destination")
    if record.get("mode") != "fixture" or record.get("training") is not False:
        raise ValueError("expected an untrained engineering fixture")
    payload = json.dumps(record, allow_nan=False, indent=2)
    with path.open("x", encoding="utf8") as stream:
        stream.write(payload + "\n")


def main():
    parser = argparse.ArgumentParser(description="Print the non-executing FG-TPL pilot plan.")
    parser.add_argument("--inventory", type=Path, help="Verify local ILOSTAT inventory in this Smith workspace")
    args = parser.parse_args()
    print(json.dumps(run(inventory=args.inventory), indent=2))
