"""Level 4 - audit. Evidence that each declared finding is a real defect.

Every test sweeps SWEEP_SIZE independent configurations and reports the rate. A
finding declared `theorem` must hold in all of them; one declared `tendency`
must match its declared rate and is never asserted as a law.
"""

from __future__ import annotations

from findings import FINDINGS
from sweep import SWEEP_SIZE, sweep  # noqa: F401


def test_every_finding_declares_a_remedy() -> None:
    """A finding without a proposed correction is a complaint, not a finding."""
    for finding in FINDINGS:
        assert finding["remedy"].strip(), f"{finding['id']} has no remedy"
        if finding.get("remedy_in_prose") is True:
            # A prose remedy rewrites text that carries no tag, so it names no
            # equation; naming one as well would contradict the declaration.
            assert not finding.get("remedy_equations"), (
                f"{finding['id']} declares a prose remedy and remedy equations")
        else:
            assert finding["remedy_equations"], f"{finding['id']} does not say what it changes"
        assert finding["becomes_invariant"], f"{finding['id']} names no invariant to become"
        assert finding["adoption"]["absent"], f"{finding['id']} has no adoption marker"
        assert finding["status"] in {"theorem", "tendency"}
        assert finding["kind"] in {
            "ill-formed", "underspecified", "missing-complement", "overstated-claim",
            "ill-posed-objective", "loose-constant",
        }


# One test_finding_<id> per declared finding, measuring the defect over sweep().


def test_no_fit_invariants_over_200_configurations():
    """A structural audit, not a claim about fitted performance or panel transfer."""
    import numpy as np
    import torch
    from FG_TPL.encoders import visible_normalize
    from FG_TPL.geometry import paired_starts
    from FG_TPL.policies import quota_weights
    from FG_TPL.prototypes import assign
    from FG_TPL.windows import normalize

    count = 0
    for case in sweep():
        x, mask = np.asarray(case["x"]), np.asarray(case["visible"])
        z = normalize(x, mask)[0]
        changed = np.where(mask, x, case["peak"])
        observed = visible_normalize(torch.tensor(changed[None]), torch.tensor(mask[None]))[0]
        np.testing.assert_allclose(z, observed.numpy()[0], atol=1e-10)
        a = normalize(x)[0]
        b = normalize(case["scale"] * x + case["shift"])[0]
        label, margin = assign([b], [a, -a])
        assert label[0] == 0 and margin[0] > .99
        assert bool(paired_starts(len(x), 2)) == (len(x) == 8)
        weights = quota_weights(case["ties"], case["quota"])
        assert np.isclose(np.sum(weights), case["quota"])
        count += 1
    assert count == SWEEP_SIZE == 200
