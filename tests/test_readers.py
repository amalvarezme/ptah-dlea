import sys
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[1] / "FG-TPL/Benchmarks/multi-output-forecasters"


def test_a_reader_counts_with_the_direction_an_observed_sentence_and_a_quote_in_the_text():
    sys.path.insert(0, str(FOLDER))
    import readers

    says = lambda direction, kind, quote: {"A-2020": {"variables": {"total": {"direction": direction, "kind": kind, "quote": quote, "from_quarter": "2019Q4", "to_quarter": "2020Q3"}}}}  # noqa: E731
    text = "The unemployment rate rose during the past year."
    raw = {"good": says("rise", "observed", text), "other": says("fall", "observed", text), "estimate": says("rise", "estimate", text), "invented": says("rise", "observed", "Unemployment went up sharply in the country.")}
    rows = [{"case": "A-2020", "input": "total", "moved": "rise", "class": c} for c in ("documented", "not stated")]
    assert readers.support(rows, {"A-2020": {"text": text, "end": 2020 * 4 + 2}}, raw) == [1]
    sys.path.remove(str(FOLDER))
