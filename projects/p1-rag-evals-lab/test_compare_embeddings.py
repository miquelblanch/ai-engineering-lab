"""Offline tests for compare_embeddings.py: no Ollama and no corpus needed."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import compare_embeddings as ce  # noqa: E402


def test_verdict_respects_the_margin():
    assert ce.verdict("old", "new", 0.745, 0.780).startswith("No clear winner")
    assert ce.verdict("old", "new", 0.745, 0.795).startswith("new wins")
    assert ce.verdict("old", "new", 0.745, 0.690).startswith("old wins")


def test_moves_counts_a_missing_document_as_last():
    def run(hits):
        return {
            "questions": [
                {"id": f"q{i}", "first_hit": {"dense": h}} for i, h in enumerate(hits, start=1)
            ]
        }

    got = ce.moves(run([None, 1, 3, None]), run([5, 2, 3, None]))
    assert got == {"up": ["q1"], "down": ["q2"], "same": ["q3", "q4"]}
