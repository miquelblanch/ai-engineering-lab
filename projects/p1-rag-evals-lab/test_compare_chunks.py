"""Tests for compare_chunks.py. No Ollama, no API key: fake answers and judge."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import answer as an  # noqa: E402
import compare_chunks as cc  # noqa: E402
import golden_set as gs  # noqa: E402
import rerank as rr  # noqa: E402
from test_answer import FakeClient  # noqa: E402


def rows(old, new):
    out = []
    for n, scores in zip(cc.SETTINGS, (old, new), strict=True):
        out += [
            {"id": f"q{i}", "chunks": n, "score": s, "cost_usd": 0.001}
            for i, s in enumerate(scores)
        ]
    return out


def test_rule_needs_four_net():
    text = cc.report(rows([0.8] * 5 + [1.0], [1.0] * 5 + [0.0]))
    assert "net gain +4" in text and "use 5 chunks" in text
    assert "pass only with 3: q5" in text
    assert "use 3 chunks" in cc.report(rows([0.0] * 3, [1.0] * 3))


def test_scores_are_saved_and_not_repeated(tmp_path):
    q = gs.Question("q1", "t", "semantic", "why?", (), ("a.md",), "", "gold")
    contexts = {n: {"q1": [rr.Candidate("a.md", f"text {n}")]} for n in cc.SETTINGS}
    client, calls = FakeClient(), []

    def judge(row):
        calls.append(row)
        return 1.0, "same", None

    answerer = an.Answerer(client, cache=tmp_path / "answers.jsonl")
    first = cc.run([q], contexts, answerer, judge, tmp_path / "scores.jsonl")
    again = cc.run([q], contexts, answerer, judge, tmp_path / "scores.jsonl")
    assert len(client.calls) == 2 and len(calls) == 2
    assert first == again and calls[0]["golden_answer"] == "gold"
