"""Offline tests for judges.py: no API key, no model calls."""

import argparse
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import golden_set as gs  # noqa: E402
import judges as jd  # noqa: E402
import planted_confirm as pc  # noqa: E402
import planted_errors as pe  # noqa: E402

ROWS = pe.build_rows(gs.load(), pc.CONFIRM, pc.KINDS)


def exam(missed=0, alarms=0, seconds=1.0):
    """Saved rows of a judge that misses some errors and fails some good answers."""
    out = []
    for r in ROWS:
        good = r["my_label"] == "ok"
        value = 1.0 if good else 0.2
        if good and alarms:
            value, alarms = 0.5, alarms - 1
        elif not good and missed:
            value, missed = 1.0, missed - 1
        out.append({"id": r["id"], "score": value, "cost_usd": 0.001, "seconds": seconds})
    return out


def result(name, **kw):
    return jd.score(name, exam(**kw))


def test_exam_counts_and_gate():
    r = result("gpt-6-luna", missed=4, alarms=2)
    assert (r["caught"], r["passed"], r["right"]) == (36, 38, 74)
    assert r["qualifies"] and r["usd_1000"] == pytest.approx(1)
    assert not result("gpt-6-luna", missed=5)["qualifies"]
    assert not result("gpt-6-luna", alarms=3)["qualifies"]
    assert not result("gpt-6-luna", seconds=16)["qualifies"]


def test_a_dearer_judge_must_win_by_more_than_a_tie():
    luna = result("gpt-6-luna", missed=3)
    assert jd.choose([luna, result("claude-sonnet-5-6")])["name"] == "gpt-6-luna"
    luna = result("gpt-6-luna", missed=4)
    assert jd.choose([luna, result("claude-sonnet-5-6")])["name"] == "claude-sonnet-5-6"


def test_same_price_prefers_a_judge_that_does_not_write_the_answers():
    both = [result("gpt-6-luna"), result("claude-haiku-5-5", missed=3)]
    assert jd.choose(both)["name"] == "claude-haiku-5-5"
    assert jd.choose([result("gpt-6-luna", missed=9)]) is None


def test_load_reads_only_complete_exams(tmp_path):
    def save(name, rows):
        text = "".join(json.dumps(r) + "\n" for r in rows)
        (tmp_path / f"planted-confirm-{name}.jsonl").write_text(text, encoding="utf-8")

    save("gpt-6-luna", exam())
    save("claude-haiku-5-5", exam()[:10])
    done, missing = jd.load(tmp_path)
    assert [r["name"] for r in done] == ["gpt-6-luna"]
    assert "claude-haiku-5-5" in missing


def test_the_local_exam_is_read_where_think_low_saves_it(tmp_path):
    args = argparse.Namespace(
        ollama=jd.LOCAL, ollama_url="http://localhost:11434", num_ctx=8192, think=jd.LOCAL_THINK
    )
    pytest.importorskip("deepeval")
    name = jd.ex8.synth_model(args)[0]
    path = tmp_path / f"planted-confirm-{jd.ex8.slug(name)}.jsonl"
    assert jd.exam_path(jd.LOCAL, tmp_path) == path


def test_a_free_local_judge_wins_a_tie():
    assert jd.choose([result("gpt-6-luna"), result(jd.LOCAL, missed=3)])["name"] == jd.LOCAL
    assert jd.choose([result("gpt-6-luna"), result(jd.LOCAL, missed=4)])["name"] == "gpt-6-luna"


@pytest.mark.parametrize(
    "name", [n for n, j in jd.JUDGES.items() if j[0] in ("openai", "anthropic")]
)
def test_models_build_with_the_listed_price(name, monkeypatch):
    pytest.importorskip("deepeval")
    provider, price_in, price_out = jd.JUDGES[name]
    monkeypatch.delenv(jd.KEYS[provider], raising=False)
    with pytest.raises(SystemExit):
        jd.build(name)
    monkeypatch.setenv(jd.KEYS[provider], "test")
    data = jd.build(name).model_data
    assert data.input_price == pytest.approx(price_in / 1e6)
    assert data.output_price == pytest.approx(price_out / 1e6)
    assert data.supports_structured_outputs
