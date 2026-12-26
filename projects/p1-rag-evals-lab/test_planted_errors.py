"""Offline tests for planted_errors.py: a fake judge, no API key."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import calibrate_judge as cj  # noqa: E402
import golden_set as gs  # noqa: E402
import planted_confirm as pc  # noqa: E402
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


CONFIRM = pe.build_rows(gs.load(), pc.CONFIRM, pc.KINDS)


def test_confirm_set_is_new_and_complete():
    first = json.loads((HERE / "exercises/ex02_labels.json").read_text(encoding="utf-8"))
    assert len(pc.CONFIRM) == 20
    assert not set(pc.CONFIRM) & (set(pe.PLANTED) | set(first["labels"]))
    assert len({r["answer"] for r in CONFIRM}) == 80
    assert sum(r["my_label"] == "ok" for r in CONFIRM) == 40


def test_verdict_follows_the_rule():
    def judge(missing, padded):
        score = {"intact": 1.0, "padded": padded, "missing": missing, "changed": 0.1}
        rows = [{**r, "score": score[r["kind"]]} for r in CONFIRM]
        return pe.verdict(rows)

    good = judge(missing=0.8, padded=1.0)
    assert "| 0.8 | 20/40 | 40/40 |" in good
    assert "| 0.9 | 40/40 | 40/40 |" in good
    assert "0.9 replaces 0.8" in good
    assert "0.8 stays" in judge(missing=0.9, padded=1.0)  # still too soft
    assert "0.8 stays" in judge(missing=0.8, padded=0.8)  # too harsh with real-looking answers
