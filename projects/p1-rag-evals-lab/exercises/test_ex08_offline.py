"""Offline tests for ex08_synthetic.py: context choice and the label table."""

import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import ex08_synthetic as ex  # noqa: E402
import retrieval as rt  # noqa: E402


def test_pick_contexts_golden_then_new():
    chunks = [
        rt.Chunk("a.md", i, t) for i, t in enumerate(["intro", "x", "the EVIDENCE here", "y", "z"])
    ]
    qs = [SimpleNamespace(relevant_docs=["a.md"], evidence="evidence  here", question="q")]
    out = ex.pick_contexts(chunks, qs, {"a.md": 2})
    assert [(c["kind"], c["chunks"]) for c in out] == [("golden", [2, 3]), ("new", [0, 1])]


def test_pick_contexts_one_per_doc_without_evidence():
    chunks = [rt.Chunk("b.md", i, "t") for i in range(3)]
    out = ex.pick_contexts(chunks, [], {"b.md": 1})
    assert [(c["kind"], c["chunks"]) for c in out] == [("golden", [0, 1])]


def test_closest_and_table():
    qs = [
        SimpleNamespace(id="q010", question="Which port must be reachable for tlsChallenge?"),
        SimpleNamespace(id="q019", question="How long before expiry does renewal start?"),
    ]
    best, score = ex.closest("When does renewal start before expiry?", qs)
    assert best == "q019" and 0 < score <= 1
    rows = [
        {
            "doc": "x/acme.md",
            "kind": "new",
            "input": "a | b",
            "expected_output": "c",
            "closest": best,
            "overlap": score,
        }
    ]
    md = ex.label_table(rows)
    assert "| 1 | acme.md | new | a \\| b | q019 |" in md
    assert "1. c" in md


def test_configured_docs_are_in_the_golden_set():
    import golden_set as gs

    used = {d for q in gs.load() for d in q.relevant_docs}
    assert set(ex.DOCS) <= used
    assert sum(ex.DOCS.values()) * ex.PER_CONTEXT == 10


def test_slug_and_ollama_model():
    assert ex.slug("qwen3.6:35b-a3b") == "qwen3.6-35b-a3b"
    args = SimpleNamespace(
        ollama="qwen3.6:35b-a3b", ollama_url="http://localhost:11434", num_ctx=8192
    )
    name, model, concurrent = ex.synth_model(args)
    assert name == "qwen3.6:35b-a3b" and concurrent == 1
    assert model.generation_kwargs == {"num_ctx": 8192}


def test_think_value_and_client():
    assert ex.think_value(None) is None
    assert ex.think_value("False") is False and ex.think_value("high") == "high"

    class C:
        def chat(self, **kw):
            return kw

    wrapped = ex._ThinkClient(C(), "low")
    assert wrapped.chat(model="m") == {"model": "m", "think": "low"}
    args = SimpleNamespace(ollama="qwen4:35b-a3b", ollama_url="u", num_ctx=8192, think="false")
    assert ex.synth_model(args)[0] == "qwen4:35b-a3b-think-false"
