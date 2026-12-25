"""Offline tests for label_answers.py: no API key, no Ollama."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import answer as an  # noqa: E402
import chat_compare as cc  # noqa: E402
import golden_set as gs  # noqa: E402
import label_answers as la  # noqa: E402

ROWS = [
    {"id": i, "question": f"{i}?", "golden_answer": "reference", "answer": "generated"}
    for i in ("q1", "q2", "q3")
]


def run(tmp_path, keys, shown=None):
    it = iter(keys)
    show = (shown if shown is not None else []).append
    return la.label(ROWS, tmp_path / "labels.json", ask=lambda _: next(it), show=show)


def test_sample_is_balanced_and_unseen():
    questions = an.pick(gs.load(), la.IDS)
    assert [q.id for q in questions] == la.IDS
    assert [q.type for q in questions].count("semantic") == 10
    first = json.loads((HERE / "exercises/ex02_labels.json").read_text(encoding="utf-8"))
    assert not set(la.IDS) & (set(first["labels"]) | set(cc.RAG_IDS))


def test_labels_and_reasons(tmp_path):
    labels = run(tmp_path, ["y", "x", "M", "c"])  # x is not a key: it asks again
    assert labels["q1"] == {"label": "ok", "why": ""}
    assert labels["q2"] == {"label": "wrong", "why": "missing"}
    assert labels["q3"] == {"label": "wrong", "why": "contradicts"}
    assert la.summary(ROWS, labels).endswith("q3 wrong contradicts\n3/3 labelled, 1 ok")


def test_stop_and_resume(tmp_path):
    assert set(run(tmp_path, ["y", "q"])) == {"q1"}
    shown = []
    assert set(run(tmp_path, ["y", "y"], shown)) == {"q1", "q2", "q3"}
    assert "q2?" in shown[0]


def test_back_corrects_the_previous_label(tmp_path):
    labels = run(tmp_path, ["y", "b", "m", "y", "y"])
    assert labels["q1"]["label"] == "wrong"
    assert len(labels) == 3


def test_saved_answers_are_reused_without_a_key(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    path = tmp_path / "answers.jsonl"
    questions = an.pick(gs.load(), ["q001", "q002"])
    path.write_text("".join(json.dumps({"id": q.id}) + "\n" for q in questions), encoding="utf-8")
    assert la.generate(questions, path) == [{"id": "q001"}, {"id": "q002"}]


def test_round_two_keeps_round_one_and_compares(tmp_path, monkeypatch, capsys):
    rows = [{"id": i, "question": "?", "golden_answer": "g", "answer": "a"} for i in la.IDS]
    first = la.LABELS.read_bytes() if la.LABELS.is_file() else None
    monkeypatch.setattr(la, "generate", lambda _: list(rows))
    monkeypatch.setattr(la, "ROUND_2", tmp_path / "round2.json")
    ask_all = la.label
    monkeypatch.setattr(la, "label", lambda r, p: ask_all(r, p, ask=lambda _: "y"))
    monkeypatch.setattr(sys, "argv", ["label_answers.py", "--round", "2"])
    la.main()
    out = capsys.readouterr().out
    # Round 1 has 12 ok: 11 of the 15 blind ones, and q024 among the 5 seen.
    assert "blind answers:           11/15" in out
    assert "judge's score seen:      1/5" in out
    assert "q008: wrong -> ok" in out
    assert (la.LABELS.read_bytes() if la.LABELS.is_file() else None) == first
