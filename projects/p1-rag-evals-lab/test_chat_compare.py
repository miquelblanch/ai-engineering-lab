"""Tests for the private-chat comparison. No API key, no Ollama, no corpus."""

import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import chat_compare as cc  # noqa: E402
import golden_set as gs  # noqa: E402

ITEM = {"id": "c1", "kind": "chat", "question": "q", "system": "s", "prompt": "p"}


def ticking():
    t = iter(range(100))
    return lambda: float(next(t))


def row(qid, side, kind="chat", first=1.0, total=2.0):
    return {
        "id": qid,
        "side": side,
        "kind": kind,
        "model": side,
        "question": f"question {qid}",
        "answer": f"{side} says",
        "first_word_s": first,
        "total_s": total,
    }


def test_rag_ids_exist_in_the_golden_set():
    assert set(cc.RAG_IDS) <= {q.id for q in gs.load()}
    assert len(cc.RAG_IDS) == 10


def test_local_first_word_ignores_reasoning_and_blank_text():
    sent = []

    def post(path, body):
        sent.append(body)
        yield {"message": {"content": "", "thinking": "hmm"}}
        yield {"message": {"content": "\n"}}
        yield {"message": {"content": "Hola"}}
        done = {"done_reason": "stop", "prompt_eval_count": 9, "eval_count": 5}
        yield {"message": {"content": ""}, "prompt_eval_duration": 2_000_000_000, **done}

    r = cc.ask_local(post, ITEM, "m", clock=ticking())
    assert (r["answer"], r["first_word_s"], r["total_s"]) == ("Hola", 1.0, 2.0)
    assert (r["read_s"], r["output_tokens"], r["complete"]) == (2.0, 5, True)
    assert sent[0]["think"] == "low" and sent[0]["options"]["num_ctx"] == cc.NUM_CTX


def test_api_stream_is_timed_and_truncation_is_flagged():
    usage = NS(input_tokens=7, output_tokens=3)
    events = [
        NS(type="response.created"),
        NS(type="response.output_text.delta", delta="Hola"),
        NS(type="response.incomplete", response=NS(usage=usage, status="incomplete")),
    ]
    client = NS(responses=NS(create=lambda **kw: iter(events)))
    r = cc.ask_api(client, ITEM, clock=ticking())
    assert (r["answer"], r["first_word_s"], r["input_tokens"]) == ("Hola", 1.0, 7)
    assert r["complete"] is False


def test_pairs_are_stable_mixed_and_complete():
    rows = [row(f"q{i:02}", s) for i in range(14) for s in ("api", "local")] + [row("x", "api")]
    got = cc.pairs(rows)
    assert got == cc.pairs(rows)
    assert len(got) == 14
    assert {tuple(p["order"]) for p in got} == {("api", "local"), ("local", "api")}


def test_votes_hide_names_map_back_and_resume(tmp_path):
    rows = [row(q, s) for q in ("q1", "q2") for s in ("api", "local")]
    for r in rows:
        r["answer"] = "text"
    shown, path = [], tmp_path / "votes.jsonl"
    replies = iter(["?", "a", "n"])
    votes = cc.run_votes(rows, path, ask=lambda _: next(replies), show=shown.append)
    assert votes[0]["winner"] == cc.pairs(rows)[0]["order"][0]
    assert votes[1]["winner"] == "neither"
    assert not any("api" in s or "local" in s for s in shown)
    assert cc.run_votes(rows, path, ask=None, show=None) == votes


def test_timing_uses_total_when_no_word_was_visible():
    table = cc.timing_table([row("c1", "local", first=None, total=9.0)])
    assert "| chat | local | 1 | 9.0 | 9.0 | 9.0 | 9.0 |" in table


def test_unsupported_reasoning_level_stops_the_run():
    def show(values):
        return lambda path, body: iter([{"thinking": {"values": values}}])

    cc.check_effort(show(["low", "xhigh"]), "m")
    with pytest.raises(SystemExit):
        cc.check_effort(show([True, False]), "m")
