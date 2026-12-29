"""The comparison of the reasons with GDP on time and one quarter late (late_read.py)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"))
import late_read as lr  # noqa: E402


def test_a_relation_is_kept_only_with_its_sign():
    a, b = np.zeros((2, len(lr.fu.NAMES), 4)), np.zeros((2, len(lr.fu.NAMES), 4))
    a[0, lr.GDP], b[0, lr.GDP] = [-1, -1, -1, 0], [-1, 1, 0, -1]
    assert lr.kept(a, b)["level"] == {"on time": [1, 2, 3], "late": [1, 2, 4], "kept": [1]}


def test_the_share_with_one_sign_leaves_out_the_empty_reasons():
    n = 12
    a, b = np.ones((n, len(lr.fu.NAMES))), np.ones((n, len(lr.fu.NAMES)))
    b[:3, lr.GDP], b[3:6, lr.GDP] = 0, -1  # three without a reason, three of the other nine with the other sign
    out = lr.same_sign(a, b, np.arange(n) % 4, np.arange(n) // 4)
    assert abs(out["GDP"]["value"] - 6 / 9) < 1e-12 and out["other inputs"]["value"] == 1
    assert abs(out["difference"]["value"] + 3 / 9) < 1e-12


def test_a_report_documents_the_movement_that_the_forecaster_reads():
    rows = [{"class": "documented", "stated": "rise"}, {"class": "states another movement", "stated": "fall"}, {"class": "only an estimate for the year", "stated": "rise"}]
    assert lr.documented(rows, ["rise", "rise", "rise"]).tolist() == [True, False, False]
    assert lr.documented(rows, ["fall", "fall", "rise"]).tolist() == [False, True, False]
