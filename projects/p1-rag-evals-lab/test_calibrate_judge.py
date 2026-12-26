"""Offline tests for calibrate_judge.py: a fake judge, no API key."""

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import calibrate_judge as cj  # noqa: E402
import label_answers as la  # noqa: E402


def rows(pairs):
    """[(my label, judge passes)] -> scored rows."""
    return [
        {
            "id": f"q{i}",
            "my_label": mine,
            "judge_pass": ok,
            "score": 0.9 if ok else 0.2,
            "golden_answer": "reference",
            "answer": "generated",
            "reason": "because",
        }
        for i, (mine, ok) in enumerate(pairs)
    ]


def test_committed_labels_cover_the_sample():
    labels = json.loads(cj.LABELS.read_text(encoding="utf-8"))["labels"]
    assert sorted(labels) == sorted(la.IDS)
    assert sum(x["label"] == "ok" for x in labels.values()) == 12


def test_kappa_matches_exercise_5():
    # 5 ok, 5 wrong; the judge passes all the ok ones and 2 wrong ones: 8/10
    r = rows([("ok", True)] * 5 + [("wrong", True)] * 2 + [("wrong", False)] * 3)
    assert cj.kappa(r) == pytest.approx(0.6)


def test_a_judge_that_passes_everything_gets_zero():
    assert cj.kappa(rows([("ok", True)] * 12 + [("wrong", True)] * 8)) == pytest.approx(0)
    assert cj.kappa(rows([("ok", True)] * 3)) is None


def test_report_separates_soft_from_harsh():
    text = cj.report(rows([("ok", True), ("wrong", True), ("ok", False), ("wrong", False)]))
    assert "Agreement: 2/4" in text
    assert "Too soft:  1  q1\n" in text
    assert "Too harsh: 1  q2\n" in text


def test_scores_are_saved_and_resumed(tmp_path):
    path = tmp_path / "scores.jsonl"
    todo = [{"id": i, "answer": "a", "my_label": "ok"} for i in ("q1", "q2")]
    calls = []

    def flaky(r):
        calls.append(r["id"])
        if calls == ["q1", "q2"]:
            raise RuntimeError("network")
        return 0.8, "fine", 0.001

    with pytest.raises(RuntimeError):
        cj.judge_rows(todo, flaky, path)
    out = cj.judge_rows(todo, flaky, path)
    assert calls == ["q1", "q2", "q2"]
    assert all(r["judge_pass"] for r in out)  # 0.80 passes, as in exercise 5


def test_mismatched_files_stop(tmp_path):
    answers = tmp_path / "answers.jsonl"
    answers.write_text('{"id": "q001"}\n', encoding="utf-8")
    with pytest.raises(SystemExit):
        cj.load_rows(answers)


def test_unsure_answers_are_left_out_and_named():
    clear, unsure = cj.split_unsure(rows([("ok", True), ("unsure", True), ("wrong", False)]))
    assert [r["id"] for r in clear] == ["q0", "q2"]
    assert unsure == ["q1"]
    assert "Agreement: 2/2" in cj.report(clear)


def test_partial_labels_are_rejected(tmp_path):
    answers = tmp_path / "answers.jsonl"
    answers.write_text("".join(f'{{"id": "{i}"}}\n' for i in la.IDS), encoding="utf-8")
    partial = tmp_path / "partial.json"
    partial.write_text('{"labels": {"q023": {"label": "unsure"}}}', encoding="utf-8")
    with pytest.raises(SystemExit):
        cj.load_rows(answers, partial)
