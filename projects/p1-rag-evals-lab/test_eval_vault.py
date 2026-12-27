"""Tests for the private-vault comparison. Fake notes and a fake embedder."""

import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval_vault as vt  # noqa: E402
import retrieval as rt  # noqa: E402
import vault_propose as vp  # noqa: E402


def fake_embed(texts):
    return [[1 + t.lower().count("disco"), 1 + t.lower().count("red"), 1] for t in texts]


@pytest.fixture
def vault(tmp_path):
    root = tmp_path / "vault"
    (root / ".obsidian").mkdir(parents=True)
    (root / ".obsidian" / "x.md").write_text("oculta")
    (root / "Copias.md").write_text("restaurar el disco")
    (root / "Copias 2.md").write_text("restaurar el disco")
    (root / "Red.md").write_text("la red usa traefik")
    (root / "Vacia.md").write_text(" \n")
    return root


def test_load_skips_hidden_empty_and_copies_and_adds_the_name(vault):
    docs = vt.load_vault(vault)
    assert len(docs) == 2
    assert docs["Red.md"].startswith("Red\n")


def test_write_then_measure(vault, tmp_path):
    docs = vt.load_vault(vault)
    indexes = vt.build_indexes(docs, fake_embed, None)
    path = tmp_path / "private" / "q.jsonl"
    order = [d for d, _ in vt.pool("traefik red", indexes, random.Random("traefik red"))]
    answers = iter(["traefik red", str(order.index("Red.md") + 1), ""])
    vt.write(docs, indexes, path, lambda _: next(answers))
    rows = vt.load_questions(path)
    assert [(r["type"], r["relevant_docs"]) for r in rows] == [("identifier", ["Red.md"])]
    assert vt.next_type(rows) == "semantic"
    data = vt.measure(rows, indexes)
    assert data["questions"][0]["first_hit"]["rrf"] == 1
    assert "traefik" not in json.dumps(data)


def test_choose_by_name_and_discard(vault):
    docs = vt.load_vault(vault)
    answers = iter(["b", "red", "nada", "1"])
    assert vt.choose([], docs, lambda _: next(answers)) == ["Red.md"]
    assert vt.choose([("a", "t")], docs, lambda _: "x") == []


def test_parse_marks():
    assert vt.parse_marks("3, 1 1", 3) == [0, 2]
    assert vt.parse_marks("4", 3) is None
    assert vt.parse_marks("", 3) is None


@pytest.mark.parametrize(
    ("rrf", "word"), [(0.75, "AYUDA"), (0.74, "SIN GANADOR"), (0.65, "PERJUDICA")]
)
def test_rule(rrf, word):
    mrr = {"bm25": 0.5, "dense": 0.7, "rrf": rrf}
    assert word in vt.verdict({s: {"all": {"MRR": v}} for s, v in mrr.items()})


def test_private_folder_is_gitignored():
    r = subprocess.run(
        ["git", "check-ignore", "-q", "data/private/vault-questions.jsonl"], cwd=rt.REPO_ROOT
    )
    assert r.returncode == 0


# ---------------------------------------------------------------- proposals


@pytest.fixture
def long_vault(tmp_path):
    root = tmp_path / "long"
    root.mkdir()
    for i in range(8):
        (root / f"Nota {i}.md").write_text(f"servicio{i} guarda el disco y la red " * 12)
    return vt.load_vault(root)


def fake_generate(prompt, schema):
    if "notes" in schema["properties"]:
        return {"notes": [1, 99]}
    return {"question": "donde guardo fotografias", "answer": "en el disco"}


def test_plain_questions_are_rewritten_without_the_words_of_the_note():
    prompts = []

    def generate(prompt, schema):
        prompts.append(prompt)
        copied = len(prompts) == 1
        return {"question": "restaurar copias" if copied else "recuperar ficheros", "answer": ""}

    q = vp.ask_question("semantic", "restaurar las copias del disco", generate)
    assert q["question"] == "recuperar ficheros" and q["overlap"] == 0
    assert "copias, restaurar" in prompts[1]


def test_nothing_to_ask_gives_no_question():
    assert vp.ask_question("identifier", "texto", lambda *_: {"question": ""}) is None
    assert vp.ask_question("identifier", "texto", lambda *_: {}) is None


def test_propose_fills_resumes_and_keeps_saved_questions(long_vault, tmp_path, monkeypatch):
    monkeypatch.setattr(vt, "PER_TYPE", 2)
    indexes = vt.build_indexes(long_vault, fake_embed, None)
    folder = tmp_path / "private"
    mine = {"id": "v001", "type": "identifier", "question": "mia", "relevant_docs": ["Nota 0.md"]}
    vp.append(folder / "vault-questions.jsonl", mine)

    answers = iter(["x", "", "", "s"])  # discard one, accept one, stop
    vt.propose(long_vault, indexes, fake_generate, folder, lambda _: next(answers))
    rows = vt.load_questions(folder / "vault-questions.jsonl")
    assert rows[0] == mine and len(rows) == 2
    proposals = {p["id"]: p for p in vp.read_jsonl(folder / "vault-proposals.jsonl")}
    source = proposals[rows[1]["proposal"]]["source"]
    assert source in rows[1]["relevant_docs"]

    answers = iter(["e", "otra pregunta", "1", "", "2"])
    vt.propose(long_vault, indexes, fake_generate, folder, lambda _: next(answers))
    rows = vt.load_questions(folder / "vault-questions.jsonl")
    assert len(rows) == 4 and len({r.get("proposal") for r in rows}) == 4
    assert "edited" in {r.get("origin") for r in rows}
    vt.measure(rows, indexes)
    assert "1 retocadas, 1 propias" in vt.question_report(rows, long_vault)


def test_the_source_is_a_candidate_even_if_no_method_finds_it(long_vault, tmp_path):
    path = tmp_path / "p.jsonl"
    vp.prepare({"semantic": 1}, long_vault, lambda *_: [("otra", "t")], fake_generate, path)
    p = vp.read_jsonl(path)[0]
    assert p["source"] in {d for d, _ in p["items"]} and p["source"] in p["suggested"]
