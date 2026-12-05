"""Offline tests for ex04_recall_rerank.py: no judge, no reranker calls."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import ex04_recall_rerank as ex  # noqa: E402
import rerank as rr  # noqa: E402
import retrieval as rt  # noqa: E402

CHUNKS = [
    rt.Chunk("ha/lts.md", 0, "Long-term statistics: an introduction."),
    rt.Chunk("ha/lts.md", 1, "To check it, look for the `state_class`\nattribute of the sensor."),
    rt.Chunk("ha/other.md", 0, "Unrelated text."),
]
EVIDENCE = "look for the `state_class` attribute of the sensor"


def test_evidence_chunk_ignores_whitespace_and_case():
    c = ex.evidence_chunk(CHUNKS, "ha/lts.md", EVIDENCE.upper())
    assert c is CHUNKS[1]
    assert ex.evidence_chunk(CHUNKS, "ha/other.md", EVIDENCE) is None
    assert ex.evidence_chunk(CHUNKS, "ha/lts.md", "") is None


def test_with_evidence_swaps_only_relevant_docs():
    ctx = [rr.Candidate("ha/lts.md", CHUNKS[0].text), rr.Candidate("ha/other.md", "x")]
    out, swapped = ex.with_evidence(ctx, ("ha/lts.md",), CHUNKS, EVIDENCE)
    assert swapped == ["ha/lts.md"]
    assert out[0].text == CHUNKS[1].text
    assert out[1] is ctx[1]


def test_with_evidence_keeps_context_when_chunk_already_there():
    ctx = [rr.Candidate("ha/lts.md", CHUNKS[1].text)]
    out, swapped = ex.with_evidence(ctx, ("ha/lts.md",), CHUNKS, EVIDENCE)
    assert swapped == [] and out == ctx


class FakeReranker:
    def __init__(self, stored):
        self._stored = stored

    def key(self, prompt):
        return "k"

    def rerank(self, question, cands):
        return rr.RerankResult(
            order=[c.doc for c in reversed(cands)],
            input_tokens=0,
            output_tokens=0,
            latency_s=0.0,
            cached=True,
            error=None,
        )


def test_reranked_top_needs_cache_in_dry_run():
    q = type("Q", (), {"question": "?"})()
    it = {"q": q, "candidates": [rr.Candidate(f"d{i}", "t") for i in range(7)]}
    assert ex.reranked_top(it, FakeReranker({}), allow_calls=False) is None
    top = ex.reranked_top(it, FakeReranker({"k": {}}), allow_calls=False)
    assert [c.doc for c in top] == ["d6", "d5", "d4", "d3", "d2"]
