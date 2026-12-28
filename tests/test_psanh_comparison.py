import json
import sys
from pathlib import Path

import numpy as np
import pytest

FOLDER = Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"


@pytest.fixture(scope="module")
def ps():
    sys.path.insert(0, str(FOLDER))
    import psanh
    yield psanh
    sys.path.remove(str(FOLDER))


def test_holm_corrects_in_order_and_never_decreases(ps):
    assert ps.holm([.01, .04, .03]) == pytest.approx([.03, .06, .06])
    assert ps.holm([.5, .9]) == pytest.approx([1., 1.])


def test_the_unit_of_the_tests_is_the_economy(ps):
    assert ps.economies({"BBB|2": 4., "AAA|1": 1., "AAA|2": 3.}).tolist() == [2., 4.]


def test_only_cells_of_both_forecasters_are_compared(ps):
    a = {f"{c}|{o}": 1. + i / 10 for i, c in enumerate("ABCDEF") for o in (1, 2)}
    got = ps.against({"a": a, "b": {k: v + 1 for k, v in a.items() if k != "A|2"}}, "a")["b"]
    assert got["cells"] == 11 and got["difference"] == pytest.approx(-1) and got["lower in"] == 6
    assert got["economies resampled"] == pytest.approx([-1, -1])


def test_the_code_gives_the_figures_published_by_the_sister_paper(ps):
    r = json.loads((FOLDER / "labor-only" / "psanh.json").read_text())  # its models, without GDP and prices
    assert r["largest distance between the outcomes of both papers"] == 0 and r["held-out cells"] == 1176
    one, path = r["published there"]["one quarter"], r["published there"]["path"]
    assert [round(one["mae"][m], 3) for m in ("PSANH", "SARIMA", "Gradient boosting", "Pooled LSTNet", "Pooled ridge")] == [.300, .328, .325, .368, .367]
    assert [round(path["mae"][m], 3) for m in ("PSANH", "SARIMA", "Gradient boosting", "Pooled LSTNet", "Pooled ridge")] == [.399, .449, .493, .457, .461]
    p = path["against PSANH"]
    assert [round(p[m]["wilcoxon holm"], 3) for m in ("SARIMA", "Gradient boosting", "Pooled LSTNet", "Pooled ridge")] == [.056, .056, .038, .035]
    assert np.round([one["mean rank"]["PSANH"], path["mean rank"]["PSANH"]], 2).tolist() == [2.79, 2.96]
