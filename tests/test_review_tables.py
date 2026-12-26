import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"


@pytest.fixture(scope="module")
def tables():
    sys.path.insert(0, str(HERE))
    import review_tables

    yield review_tables
    sys.path.remove(str(HERE))


def test_an_empty_quote_stays_empty_and_no_quote_becomes_a_formula(tables):
    assert tables.flat("") == ""
    assert tables.flat("-0.3 points\nin 2009") == "'-0.3 points in 2009"
    assert tables.flat("The rate fell\n to 4.9%") == "The rate fell to 4.9%"


def test_every_used_file_name_finds_its_link(tables, tmp_path):
    for d in ("ec", "eclac", "national"):
        (tmp_path / "complementary" / d).mkdir(parents=True)
    (tmp_path / "complementary/ec/sources.txt").write_text("ec-2020-autumn https://a.example/x.pdf\n")
    (tmp_path / "complementary/national/sources.txt").write_text("PER_2024-12_bank https://b.example/y.pdf (chapter 3)\n")
    (tmp_path / "complementary/eclac/jobs.txt").write_text("eclac-2008-whole.pdf https://c.example/w\neclac-2008-CHL-1.pdf https://c.example/1\n")
    found = tables.links(tmp_path)
    assert found["ec-2020-autumn"] == "https://a.example/x.pdf" and found["PER_2024-12_bank"].endswith("(chapter 3)")
    assert found["eclac-2008-whole"].endswith("/w") and found["eclac-2008-CHL"].endswith("/1")
    assert {f"ec-{y}-autumn" for y in (2009, 2010, 2011, 2012, 2013, 2014, 2016, 2023, 2024, 2025)} <= set(found)
