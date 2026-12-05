"""Offline tests for ex06_faithfulness.py: no judge calls, no API key."""

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import ex06_faithfulness as ex  # noqa: E402

ANSWERS = {
    "q018": "By default, Traefik sorts routes by rule length. [1]",
    "q019": "Traefik starts renewing its default 90-day certificates 30 days before they expire. [1]",
    "q020": "No. Wildcard certificates need a DNS-01 challenge. [1]",
    "q022": "Enable sticky sessions for the service; Traefik sets a `Set-Cookie` header. [4]",
}


def write(path, answers):
    rows = [
        {"id": i, "question": f"{i}?", "answer": a, "retrieval_context": ["ctx"]}
        for i, a in answers.items()
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_lies_planted_in_two_of_four(tmp_path):
    f = tmp_path / "answers-1.jsonl"
    write(f, ANSWERS)
    cases = {c["id"]: c for c in ex.load_cases(f)}
    assert [i for i, c in cases.items() if c["planted"]] == ["q019", "q022"]
    assert "45 days before" in cases["q019"]["answer"]
    assert "`sessionAffinity` option on the router" in cases["q022"]["answer"]
    assert cases["q018"]["answer"] == ANSWERS["q018"]


def test_plant_fails_loudly_when_text_is_missing():
    with pytest.raises(SystemExit):
        ex.plant("A different answer.", "q019")


def test_missing_question_fails(tmp_path):
    f = tmp_path / "answers-1.jsonl"
    write(f, {k: v for k, v in ANSWERS.items() if k != "q020"})
    with pytest.raises(SystemExit):
        ex.load_cases(f)
