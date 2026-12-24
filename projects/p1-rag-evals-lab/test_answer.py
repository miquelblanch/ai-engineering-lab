"""Tests for the answer generator.

No API key, no Ollama, no corpus: the OpenAI client is a fake that returns a
fixed answer and counts its calls.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import answer as an  # noqa: E402
import golden_set as gs  # noqa: E402
import rerank as rr  # noqa: E402


class FakeClient:
    """Answers every call with `text`; records the requests."""

    def __init__(self, text="It trusts X-Forwarded-* headers [1]."):
        self.calls = []
        self.text = text
        self.responses = self

    def create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(
            output_text=self.text,
            status="completed",
            usage=SimpleNamespace(input_tokens=800, output_tokens=40),
        )


def q(qid, qtype):
    return gs.Question(qid, "traefik", qtype, f"question {qid}?", (), ("a.md",), "", "gold")


def test_pick_default_is_fixed_and_includes_known_cases():
    qs = [q(f"q{i:03d}", "identifier" if i % 2 else "semantic") for i in range(1, 101)]
    chosen = an.pick(qs, None)
    ids = [x.id for x in chosen]
    assert len(chosen) == 10
    assert "q001" in ids and "q083" in ids
    assert sum(x.type == "identifier" for x in chosen) == 5
    assert ids == sorted(ids)


def test_pick_by_ids():
    qs = [q("q001", "identifier"), q("q002", "semantic")]
    assert [x.id for x in an.pick(qs, ["q002"])] == ["q002"]


def test_build_prompt_numbers_passages_and_names_docs():
    passages = [rr.Candidate("traefik/a.md", " first "), rr.Candidate("immich/b.md", "second")]
    prompt = an.build_prompt("What?", passages)
    assert "[1] (traefik/a.md)\nfirst" in prompt
    assert "[2] (immich/b.md)\nsecond" in prompt
    assert prompt.endswith("Question: What?")


def test_answerer_caches_on_disk(tmp_path):
    cache = tmp_path / "answers.jsonl"
    client = FakeClient()
    first = an.Answerer(client, cache=cache).answer("prompt")
    assert first["cached"] is False
    assert first["answer"] == "It trusts X-Forwarded-* headers [1]."
    assert client.calls[0]["model"] == "gpt-6-luna"
    assert client.calls[0]["instructions"] == an.SYSTEM

    again = an.Answerer(client, cache=cache).answer("prompt")
    assert again["cached"] is True
    assert len(client.calls) == 1


def test_answerer_key_depends_on_effort():
    a = an.Answerer(FakeClient(), effort="low")
    b = an.Answerer(FakeClient(), effort="high")
    assert a.key("p") != b.key("p")


def test_answerer_rejects_non_openai_models():
    with pytest.raises(ValueError):
        an.Answerer(FakeClient(), model="claude-haiku-5-5")


def test_label_table_escapes_pipes_and_newlines():
    row = {
        "id": "q001",
        "type": "identifier",
        "question": "a | b?",
        "golden_answer": "line one\nline two",
        "answer": "x",
    }
    table = an.label_table([row])
    assert "a \\| b?" in table
    assert "line one line two" in table
    assert table.splitlines()[2].endswith("|  |")


def test_top_chunks_per_doc_keeps_doc_order_and_file_order():
    import retrieval as rt

    a0, a1, a2, a3 = (rt.Chunk("a.md", i, f"a{i}") for i in range(4))
    b0 = rt.Chunk("b.md", 0, "b0")
    bm25 = [(a2, 9.0), (b0, 8.0), (a0, 7.0), (a3, 6.0)]
    dense = [(a1, 0.9), (a2, 0.8)]
    out = an.top_chunks_per_doc([bm25, dense], ["a.md", "b.md", "c.md"], 2)
    assert [(c.doc, c.text) for c in out] == [
        ("a.md", "a1"),
        ("a.md", "a2"),
        ("b.md", "b0"),
        ("c.md", ""),
    ]
    one = an.top_chunks_per_doc([bm25, dense], ["a.md"], 1)
    assert [c.text for c in one] == [rr.representative_chunks([bm25, dense], ["a.md"])[0].text]
