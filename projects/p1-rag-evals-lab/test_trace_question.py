"""Tests for the traced question. No Langfuse server, no Ollama, no API key.

The Langfuse client is the real one, with an in-memory exporter instead of the
network, so the tests check what would be sent.
"""

import json
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

pytest.importorskip("langfuse")

import answer as an  # noqa: E402
import golden_set as gs  # noqa: E402
import rerank as rr  # noqa: E402
import trace_question as tq  # noqa: E402
from langfuse import Langfuse  # noqa: E402
from opentelemetry.sdk.trace import TracerProvider  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (  # noqa: E402
    InMemorySpanExporter,
)

Q = gs.Question("q083", "ha", "semantic", "How long?", (), ("a.md",), "", "Ten days.")


class FakeOpenAI:
    def __init__(self):
        self.responses = self

    def create(self, **kw):
        return SimpleNamespace(
            output_text="Ten days [1].",
            status="completed",
            usage=SimpleNamespace(input_tokens=1_000_000, output_tokens=1_000_000),
        )


@pytest.fixture
def traced(monkeypatch):
    exporter = InMemorySpanExporter()
    lf = Langfuse(
        public_key=f"pk-lf-{uuid.uuid4()}",  # the SDK reuses one client per key
        secret_key="sk-lf-test",
        base_url="http://localhost:9",
        span_exporter=exporter,
        tracer_provider=TracerProvider(),
    )
    scores = []
    monkeypatch.setattr(lf, "create_score", lambda **kw: scores.append(kw))

    def run(judge=None):
        result = tq.trace_question(
            lf, Q, lambda _: [rr.Candidate("a.md", "10 days")], an.Answerer(FakeOpenAI()), judge
        )
        lf.flush()
        return result, {s.name: s for s in exporter.get_finished_spans()}, scores

    return run


def attr(span, name):
    return span.attributes[f"langfuse.observation.{name}"]


def test_the_three_steps_hang_from_the_question(traced):
    r, spans, _ = traced(lambda row: (1.0, "same fact", None))
    assert set(spans) == {"question", "search", "answer", "judge"}
    root = spans["question"].context.span_id
    assert all(spans[s].parent.span_id == root for s in ("search", "answer", "judge"))
    assert list(r["seconds"]) == ["search", "answer", "judge"]


def test_search_and_answer_record_what_went_in_and_out(traced):
    r, spans, _ = traced()
    assert json.loads(attr(spans["search"], "output")) == [{"doc": "a.md", "text": "10 days"}]
    assert "10 days" in attr(spans["answer"], "input")
    cost = json.loads(attr(spans["answer"], "cost_details"))
    assert cost == {"input": 0.10, "output": 0.50}
    assert r["cost_usd"] == pytest.approx(0.60)


def test_judge_sees_the_reference_and_its_score_goes_to_the_trace(traced):
    seen = []
    r, _, scores = traced(lambda row: (seen.append(row), (0.4, "missing", None))[1])
    assert seen[0]["golden_answer"] == "Ten days."
    assert scores[0]["trace_id"] == r["trace_id"]
    assert (scores[0]["name"], scores[0]["value"]) == ("correctness", 0.4)
    assert "fail" in tq.report(r)


def test_without_judge_there_is_no_score(traced):
    r, spans, scores = traced()
    assert "judge" not in spans and not scores and r["score"] is None
