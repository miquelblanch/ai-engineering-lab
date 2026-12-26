"""Offline tests for planted_errors.py: a fake judge, no API key."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import calibrate_judge as cj  # noqa: E402
import golden_set as gs  # noqa: E402
import planted_errors as pe  # noqa: E402
import settle_labels as sl  # noqa: E402

ROWS = pe.build_rows(gs.load())


def test_every_reference_with_two_facts_is_used():
    assert sorted(pe.PLANTED) == sorted(i for i, f in sl.FACTS.items() if len(f) > 1)
    assert len(ROWS) == 51
    assert len({r["answer"] for r in ROWS}) == 51


def test_truth_comes_from_the_kind():
    assert {(r["kind"], r["my_label"]) for r in ROWS} == {
        ("intact", "ok"),
        ("missing", "wrong"),
        ("changed", "wrong"),
    }


def test_a_judge_that_passes_everything_misses_every_error(tmp_path):
    scored = cj.judge_rows(ROWS, lambda _: (1.0, "fine", 0.0), tmp_path / "s.jsonl")
    text = pe.report(scored)
    assert "| intact | pass | 17/17 |" in text
    assert "| missing | fail | 0/17 |" in text
    assert "Missed errors: 34" in text
    assert "False alarms:  0\n" in text


def test_a_perfect_judge_makes_no_mistakes(tmp_path):
    def perfect(r):
        return (1.0 if r["kind"] == "intact" else 0.3), "because", 0.0

    text = pe.report(cj.judge_rows(ROWS, perfect, tmp_path / "s.jsonl"))
    assert "Missed errors: 0\nFalse alarms:  0" in text
