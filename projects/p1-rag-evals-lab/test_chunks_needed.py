"""Tests for chunks_needed.py. No Ollama, no corpus."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import answer as an  # noqa: E402
import chunks_needed as cn  # noqa: E402
import golden_set as gs  # noqa: E402
import retrieval as rt  # noqa: E402

INTRO, YAML, OPTIONS, OTHER = (
    rt.Chunk("a.md", 0, "intro"),
    rt.Chunk("a.md", 1, "amount: 10"),
    rt.Chunk("a.md", 2, "responds with `HTTP 429`\n if exceeded"),
    rt.Chunk("b.md", 0, "other"),
)
HITS = [
    [(INTRO, 9.0), (OTHER, 8.0), (OPTIONS, 1.0)],
    [(YAML, 0.9), (INTRO, 0.8), (OTHER, 0.7), (OPTIONS, 0.1)],
]
Q = gs.Question("q008", "t", "identifier", "?", (), ("a.md",), "`HTTP 429` if exceeded", "429")


def test_order_is_the_one_the_generator_uses():
    order = cn.order_in_doc(HITS, "a.md")
    for n in (1, 2, 3):
        chosen = {c.text for c in an.top_chunks_per_doc(HITS, ["a.md"], n)}
        assert chosen == {c.text for c in order[:n]}


def test_needed_counts_chunks_until_the_evidence():
    assert cn.needed(Q, HITS, ["a.md", "b.md"]) == 3
    assert cn.needed(Q, HITS, ["b.md"]) is None


def test_reports():
    assert "3. responds" in cn.show(Q, HITS, ["a.md"]) and "<-- here" in cn.show(Q, HITS, ["a.md"])
    text = cn.summary([1, 3, None])
    assert "1/3" in text and "2/3  <-- now" in text
