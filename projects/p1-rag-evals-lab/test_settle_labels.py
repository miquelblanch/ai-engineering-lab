"""Offline tests for settle_labels.py: no API key, no Ollama."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import label_answers as la  # noqa: E402
import settle_labels as sl  # noqa: E402

ROWS = [
    {"id": i, "question": f"{i}?", "golden_answer": "g", "answer": "a"} for i in ("q024", "q029")
]


def run(tmp_path, keys, shown=None):
    it = iter(keys)
    show = (shown if shown is not None else []).append
    return sl.settle(ROWS, tmp_path / "s.json", ask=lambda _: next(it), show=show)


def test_rounds_differ_in_five_answers():
    first, second = (
        json.loads(f.read_text(encoding="utf-8"))["labels"] for f in (sl.ROUND_1, sl.ROUND_2)
    )
    assert sl.flipped(first, second) == ["q023", "q025", "q036", "q041", "q079"]
    assert sum(x["label"] == "ok" for x in first.values()) == 12
    assert sum(x["label"] == "ok" for x in second.values()) == 17
    assert "blind answers:           12/15" in la.compare_rounds(first, second)


def test_every_sampled_question_has_its_facts():
    assert sorted(sl.FACTS) == sorted(la.IDS)
    assert all(sl.FACTS.values())


def test_the_rule_decides_the_label():
    assert sl.verdict(["y", "y"], "n") == "ok"
    assert sl.verdict(["y", "n"], "n") == "wrong"
    assert sl.verdict(["y", "y"], "y") == "wrong"
    assert sl.verdict(["y", "?"], "n") == "unsure"
    assert sl.verdict(["n", "?"], "n") == "wrong"


def test_settle_stops_and_resumes_without_showing_labels(tmp_path):
    shown = []
    assert set(run(tmp_path, ["y", "x", "n", "n", "q"], shown)) == {"q024"}
    done = run(tmp_path, ["y", "n"], shown)
    assert done["q024"] == {"label": "wrong", "facts": "yn", "contradicts": "n"}
    assert done["q029"]["label"] == "ok"
    assert "wrong" not in "".join(shown)
    assert sl.summary(["q024", "q029"], done).endswith("2/2 settled")
