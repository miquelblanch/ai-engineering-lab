"""Tests for compare_chunking.py. No Ollama, no corpus."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import compare_chunking as cc  # noqa: E402
import golden_set as gs  # noqa: E402
import retrieval as rt  # noqa: E402

DOC = "# Limit\nintro\n```yaml\n# limit\namount: 10\n```\nreturns HTTP 429\n"
Q = gs.Question("q1", "t", "identifier", "limit", (), ("a.md",), "returns HTTP 429", "429")


def test_measure_finds_the_evidence_and_the_document():
    chunks = rt.chunk("a.md", DOC, skip_code=True)
    row = cc.measure([Q], chunks, [rt.BM25(chunks)])[0]
    assert row["arrives"] and row["reachable"]
    assert row["mrr"] == row["recall5"] == 1


def _rows(arrives):
    return [
        {"id": i, "arrives": a, "reachable": True, "words": 9, "mrr": 1, "recall5": 1}
        for i, a in arrives.items()
    ]


def test_rule_accepts_a_tie_and_rejects_a_loss():
    sizes = {"now": [5, 50], "new": [55]}
    now = _rows({"q1": True, "q2": False, "q3": True})
    tie = cc.report(
        {"now": now, "new": _rows({"q1": False, "q2": True, "q3": True})}, sizes, {"q1", "q2"}
    )
    assert "+0 of 2" in tie and "worth the paid test" in tie
    assert "only with the new cut: q2" in tie
    loss = cc.report(
        {"now": now, "new": _rows({"q1": False, "q2": False, "q3": True})}, sizes, {"q1", "q2"}
    )
    assert "-1 of 2" in loss and "the old cut stays" in loss
