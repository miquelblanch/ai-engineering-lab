"""Offline tests for ex05_geval_labels.py: no judge calls, no API key."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import ex05_geval_labels as ex  # noqa: E402


def write_answers(path, ids):
    rows = [{"id": i, "question": f"{i}?", "golden_answer": "g", "answer": "a"} for i in ids]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_labels_file_has_ten_labels():
    labels = json.loads(ex.LABELS.read_text(encoding="utf-8"))["labels"]
    assert len(labels) == 10
    assert set(labels.values()) <= {"ok", "wrong"}


def test_load_rows_attaches_labels_and_skips_unlabelled(tmp_path):
    answers = tmp_path / "answers-1.jsonl"
    write_answers(answers, ["q001", "q004", "q999"])
    rows = ex.load_rows(answers)
    assert [(r["id"], r["my_label"]) for r in rows] == [("q001", "wrong"), ("q004", "ok")]


def test_newest_answers_picks_latest(tmp_path):
    write_answers(tmp_path / "answers-20261204-073533.jsonl", [])
    write_answers(tmp_path / "answers-20261205-090000.jsonl", [])
    assert ex.newest_answers(tmp_path).name == "answers-20261205-090000.jsonl"


def test_agreement_counts_matches():
    rows = [
        {"id": "a", "my_label": "ok", "judge_pass": True, "score": 0.9},
        {"id": "b", "my_label": "wrong", "judge_pass": True, "score": 0.85},
        {"id": "c", "my_label": "wrong", "judge_pass": False, "score": 0.2},
    ]
    agreed, disagree = ex.agreement(rows)
    assert agreed == 2
    assert [r["id"] for r in disagree] == ["b"]
    assert "| b | wrong | 0.85 | ok | **no** |" in ex.table(rows)
