"""Does hybrid search also win on my own notes?

Same three retrievers, chunker and metrics as eval_retrieval.py, on a private
Obsidian vault. Everything runs on this machine: the only model is the embedding
model in Ollama. Notes, questions and per-question results stay in data/private/
(gitignored), and the summary on screen holds only averages and counts.

    --propose   a local model proposes the questions, you review them
    --write     write every question yourself
    (no flag)   measure BM25, dense and RRF with those questions

Proposing: see vault_propose.py, also for the bias it brings and how it is reduced.
It keeps the questions already saved and only fills what is missing. The slow part
comes first and needs nobody; run it again to resume.

Writing: 15 questions around an exact name and 15 in plain words, alternating.
You write the question first. Then you see the top 5 of BM25 and of dense mixed
in random order, without saying which method found what, and you mark every note
that answers it. If none does, you can look a note up by name. Marking only what
one method finds would favour that method. Run it again to resume.

Rule, fixed on 2026-12-27 before any question was written: hybrid search helps
on my notes if its MRR over all questions is at least 0.05 above the best single
retriever. At 0.05 or more below, it hurts. In between, no clear winner.
30 questions are few, so questions won and lost are reported next to the average.

Three things differ from the public corpus: the note name goes in front of the
text, because most notes have no heading; notes with the same text count once;
and hidden folders are skipped.

Run from the repo root:
    uv run --group p1 python projects/p1-rag-evals-lab/eval_vault.py --vault PATH --propose
    uv run --group p1 python projects/p1-rag-evals-lab/eval_vault.py --vault PATH
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import random
import sys
from collections.abc import Callable
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import eval_retrieval as ev  # noqa: E402
import retrieval as rt  # noqa: E402
import vault_propose as vp  # noqa: E402

PRIVATE = rt.REPO_ROOT / "data" / "private"
QUESTIONS = PRIVATE / "vault-questions.jsonl"
PROPOSALS = PRIVATE / "vault-proposals.jsonl"
DISCARDED = PRIVATE / "vault-discarded.jsonl"
PER_TYPE = 15
POOL = 5
DEPTH = 20
MARGIN = 0.05
SYSTEMS = ["bm25", "dense", "rrf"]
ASK = {
    "identifier": "con un NOMBRE EXACTO (una herramienta, un servicio, un comando)",
    "semantic": "con TUS PALABRAS, sin usar el nombre exacto que sale en la nota",
}


def load_vault(vault: Path) -> dict[str, str]:
    """{relative path: note name + text}, without empty notes or exact copies."""
    docs: dict[str, str] = {}
    seen: set[str] = set()
    for path in sorted(vault.rglob("*.md")):
        rel = path.relative_to(vault)
        if any(part.startswith(".") for part in rel.parts) or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        docs[rel.as_posix()] = f"{path.stem}\n\n{text}"
    if not docs:
        raise SystemExit(f"No hay notas .md en {vault}")
    return docs


def build_indexes(docs: dict[str, str], embed: rt.Embedder, cache: Path | None) -> dict:
    chunks = rt.chunk_corpus(docs)
    print(f"{len(docs)} notas, {len(chunks)} trozos. Preparando el buscador...", file=sys.stderr)
    return {"bm25": rt.BM25(chunks), "dense": rt.DenseIndex(chunks, embed, cache)}


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    return vp.read_jsonl(path)


def pool(question: str, indexes: dict, rng: random.Random) -> list[tuple[str, str]]:
    """Top notes of both single retrievers, shuffled, each with a passage to read."""
    found: dict[str, str] = {}
    for index in indexes.values():
        hits = index.search(question)
        passages = {}
        for c, _ in hits:
            passages.setdefault(c.doc, c.text)
        for doc in rt.to_doc_ranking(hits, POOL):
            found.setdefault(doc, passages[doc])
    items = sorted(found.items())
    rng.shuffle(items)
    return items


def parse_marks(raw: str, n: int) -> list[int] | None:
    """'1 3' or '1,3' as indexes from 0. None if anything is not a number on screen."""
    parts = raw.replace(",", " ").split()
    if not parts or not all(p.isdecimal() and 1 <= int(p) <= n for p in parts):
        return None
    return sorted({int(p) - 1 for p in parts})


def choose(items: list[tuple[str, str]], docs: dict[str, str], ask: Callable = input) -> list[str]:
    """Notes that answer the question; an empty list drops the question."""
    while True:
        for i, (doc, passage) in enumerate(items, start=1):
            print(f"\n[{i}] {doc}\n    {' '.join(passage.split()[:60])}")
        raw = ask(
            "\nNúmeros de TODAS las notas que responden (ej. 1 3), "
            "b = buscar por nombre, x = descartar la pregunta: "
        ).strip()
        if raw.lower() == "x":
            return []
        if raw.lower() == "b":
            name = ask("Parte del nombre de la nota: ").strip().lower()
            extra = [d for d in docs if name and name in d.lower()][:10]
            known = {d for d, _ in items}
            items = items + [(d, docs[d]) for d in extra if d not in known]
            if not extra:
                print("Ninguna nota con ese nombre.")
            continue
        marks = parse_marks(raw, len(items))
        if marks is None:
            print("No lo he entendido.")
            continue
        return [items[i][0] for i in marks]


def next_type(done: list[dict]) -> str | None:
    counts = {t: sum(q["type"] == t for q in done) for t in ASK}
    kind = min(counts, key=counts.get)
    return kind if counts[kind] < PER_TYPE else None


def write(docs: dict[str, str], indexes: dict, path: Path = QUESTIONS, ask: Callable = input):
    done = load_questions(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    while kind := next_type(done):
        print(f"\n{'=' * 60}\nPregunta {len(done) + 1} de {2 * PER_TYPE}, {ASK[kind]}")
        question = ask("Escríbela (Intro vacío = parar y seguir otro día): ").strip()
        if not question:
            break
        relevant = choose(pool(question, indexes, random.Random(question)), docs, ask)
        if not relevant:
            print("Descartada.")
            continue
        row = {"id": f"v{len(done) + 1:03}", "type": kind, "question": question}
        done.append(row | {"relevant_docs": relevant})
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(done[-1], ensure_ascii=False) + "\n")
    print(f"\nGuardadas {len(done)} de {2 * PER_TYPE} preguntas.")


def propose(
    docs: dict[str, str],
    indexes: dict,
    generate: vp.Generate,
    folder: Path = PRIVATE,
    ask: Callable = input,
):
    """Fill the missing questions of each type with reviewed proposals."""
    path = folder / QUESTIONS.name
    proposals, discarded = folder / PROPOSALS.name, folder / DISCARDED.name

    def search(question: str, rng: random.Random) -> list[tuple[str, str]]:
        return pool(question, indexes, rng)

    while True:
        done = load_questions(path)
        missing = {t: PER_TYPE - sum(q["type"] == t for q in done) for t in ASK}
        if max(missing.values()) <= 0:
            break
        used = {q.get("proposal") for q in done} | {d["id"] for d in vp.read_jsonl(discarded)}
        waiting = [p for p in vp.read_jsonl(proposals) if p["id"] not in used]
        ready = [p for p in waiting if missing[p["type"]] > 0]
        # Prepare the whole batch before the first review, so nobody waits in the middle.
        if not ready or not all(
            any(p["type"] == t for p in ready) for t, n in missing.items() if n > 0
        ):
            need = {
                t: max(0, math.ceil(vp.SPARE * n) - sum(p["type"] == t for p in ready))
                for t, n in missing.items()
            }
            print(f"Preparando {sum(need.values())} propuestas. Puedes dejarlo solo.", flush=True)
            if not vp.prepare(need, docs, search, generate, proposals):
                print("No quedan notas de las que sacar preguntas.")
                break
            continue
        p = max(ready, key=lambda p: missing[p["type"]])  # the first of the type most needed
        names = {"identifier": "con un nombre exacto", "semantic": "con palabras corrientes"}
        print(f"\n{'=' * 60}\nPregunta {len(done) + 1} de {2 * PER_TYPE}, {names[p['type']]}")
        try:
            row = vp.review(p, docs, search, choose, ask)
        except EOFError:
            break
        if row is None:
            vp.append(discarded, {"id": p["id"], "type": p["type"]})
            continue
        head = {"id": f"v{len(done) + 1:03}", "type": p["type"], "proposal": p["id"]}
        vp.append(path, head | row)
    print(f"\nGuardadas {len(load_questions(path))} de {2 * PER_TYPE} preguntas.")


def question_report(questions: list[dict], docs: dict[str, str]) -> str:
    """Where the questions come from and how many of their words the notes contain."""
    origins = [q.get("origin", "own") for q in questions]
    names = {"proposed": "propuestas tal cual", "edited": "retocadas", "own": "propias"}
    lines = [", ".join(f"{origins.count(o)} {name}" for o, name in names.items())]
    changed = sum(q.get("notes_changed", False) for q in questions)
    lines.append(f"notas sugeridas que corregiste: en {changed} preguntas")
    for kind in ASK:
        shares = [
            max(vp.overlap(q["question"], docs[d]) for d in q["relevant_docs"])
            for q in questions
            if q["type"] == kind
        ]
        if shares:
            mean = sum(shares) / len(shares)
            lines.append(f"palabras de la pregunta que salen en la nota ({kind}): {mean:.0%}")
    return "\n".join(lines)


def measure(questions: list[dict], indexes: dict) -> dict:
    rows = []
    for q in questions:
        rel = q["relevant_docs"]
        r = {n: rt.to_doc_ranking(ix.search(q["question"]), DEPTH) for n, ix in indexes.items()}
        r["rrf"] = rt.rrf([r["bm25"], r["dense"]])
        rows.append(
            {
                "id": q["id"],
                "type": q["type"],
                "first_hit": {s: ev.first_hit(r[s], rel) for s in SYSTEMS},
                "scores": {s: {m: f(r[s], rel) for m, f in ev.METRICS.items()} for s in SYSTEMS},
            }
        )
    return {"config": {"systems": SYSTEMS, "depth": DEPTH}, "questions": rows}


def verdict(summary: dict) -> str:
    mrr = {s: summary[s]["all"]["MRR"] for s in SYSTEMS}
    gap = round(mrr["rrf"] - max(mrr["bm25"], mrr["dense"]), 6)
    if gap >= MARGIN:
        word = "la híbrida AYUDA"
    elif gap <= -MARGIN:
        word = "la híbrida PERJUDICA"
    else:
        word = "SIN GANADOR CLARO"
    return f"{word} (diferencia de MRR con el mejor método suelto: {gap:+.3f})"


def head_to_head(rows: list[dict], other: str) -> str:
    """Questions where RRF puts the first right note higher / lower than `other`."""
    pairs = [(q["scores"]["rrf"]["MRR"], q["scores"][other]["MRR"]) for q in rows]
    up, down = sum(a > b for a, b in pairs), sum(a < b for a, b in pairs)
    same = len(pairs) - up - down
    return f"híbrida contra {other}: mejor en {up}, peor en {down}, igual en {same}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--vault", type=Path, default=os.environ.get("PRIVATE_CORPUS_DIR"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--propose", action="store_true")
    mode.add_argument("--write", action="store_true")
    p.add_argument("--generator", default=vp.MODEL)
    p.add_argument("--model", default="bge-m3")
    p.add_argument("--ollama-url", default="http://localhost:11434")
    args = p.parse_args()
    if not args.vault or not Path(args.vault).is_dir():
        raise SystemExit("Indica la carpeta de las notas con --vault")

    questions = load_questions()
    if not (args.write or args.propose) and not questions:
        raise SystemExit("Todavía no hay preguntas: ejecuta primero con --propose")
    docs = load_vault(Path(args.vault))
    missing = [q["id"] for q in questions if not set(q["relevant_docs"]) <= set(docs)]
    if missing and not (args.write or args.propose):
        raise SystemExit(f"Notas movidas o borradas desde que las marcaste: {' '.join(missing)}")
    cache = PRIVATE / f"embeddings-{args.model.replace('/', '_')}.npz"
    indexes = build_indexes(docs, rt.ollama_embedder(args.model, args.ollama_url), cache)
    if args.write:
        write(docs, indexes)
        return

    if args.propose:
        import ollama

        client = ollama.Client(host=args.ollama_url, timeout=900)
        propose(docs, indexes, vp.ollama_generate(client, args.generator))
        return

    data = measure(questions, indexes)
    summary = ev.summarise(data)
    out = PRIVATE / f"vault-run-{dt.datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps(data | {"summary": summary}, indent=2) + "\n", encoding="utf-8")
    print(f"\n{len(questions)} preguntas\n\n{ev.table(summary)}\n")
    for other in ("bm25", "dense"):
        print(head_to_head(data["questions"], other))
    print(f"\n{question_report(questions, docs)}")
    print(f"\n{verdict(summary)}")


if __name__ == "__main__":
    main()
