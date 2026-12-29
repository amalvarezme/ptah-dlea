"""The tables of PTAH-DLEA are those that the stored readings give, and hold the values that the paper states."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "FG-TPL/Benchmarks/multi-output-forecasters"))
import panel  # noqa: E402

STORED = ROOT / "PTAH-DLEA/Results"
rows = lambda f: list(csv.reader(open(f)))  # noqa: E731


def test_stored_tables_follow_the_readings(tmp_path):
    panel.write(out=tmp_path)
    files = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_file())
    assert len(files) == 4
    assert all((tmp_path / f).read_text() == (STORED / f).read_text() for f in files)


def test_values_of_the_paper():
    a = {r[0]: r for r in rows(STORED / "tables/accuracy.csv")}
    assert len(a) == 13 and a["PTAH"][1] == "0.299" and a["PTAH"][4] == "0.401" and a["TabICLv2"][1] == "0.290" and a["PSANH"][6] == "0.724"
    c = {(r[0], r[1]): r[2:] for r in rows(STORED / "tables/reasons_and_reports.csv")[1:]}
    assert ["0.064", "0.020", "0.110", "yes"] in c.values() and ["0.220", "0.133", "0.312", "yes"] in c.values() and ["0.000", "-0.025", "0.026", "no"] in c.values()


def test_a_small_negative_number_is_written_as_zero():
    assert panel.n(-.0004) == "0.000" and panel.n(-.0006) == "-0.001" and panel.n(.25, 1) == "0.2"
