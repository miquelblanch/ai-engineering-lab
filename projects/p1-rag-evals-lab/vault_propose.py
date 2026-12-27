"""A local model proposes the vault questions; I accept, edit or discard them.

Used by `eval_vault.py --propose`. Two stages, so the slow part needs nobody:

1. Prepare (unattended). For a random note, the local model writes one question.
   BM25 and dense then search it, and the model suggests which of the notes
   found, plus the note it started from, answer it.
2. Review. For each proposal: accept, edit, discard or write my own, and confirm
   the suggested notes. The other candidates are listed by name, so another valid
   note can be added.

The bias to watch: a question written from a note tends to copy its words, and
that favours keyword search. For questions in plain words the model is told not
to reuse the note's vocabulary, the shared words are counted, and it rewrites the
question up to twice without them; the least similar version stays. The measured
overlap is reported with the results. It is reduced, not removed, and rewording
can also push the other way, in favour of dense search.

The source note is always a candidate, even if no method finds it: otherwise the
questions on which every method fails would disappear.

Nothing leaves the machine: the model runs in Ollama and files go to data/private/.
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from collections.abc import Callable
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import retrieval as rt  # noqa: E402

MODEL = "muse-glimmer-1.5:30b"
THINK = "low"
MIN_WORDS = 40  # shorter passages rarely hold something to ask about
SPARE = 1.5  # proposals prepared per question still needed
REWRITES = 2
MAX_OVERLAP = 0.34  # plain-words questions: rewrite above this share of shared words

Generate = Callable[[str, dict], dict]

# Words of 4+ letters that say nothing about the topic (already without accents).
STOP = set(
    "como cual cuales cuando cuanto cuantos donde para pero porque quien sobre este esta estos "
    "estas esto desde hasta entre tiene tengo hacer hago puedo puede debo debe cada algo otro "
    "otra what when where which with from that this does have should".split()
)

ASK = """Eres Miquel y buscas algo en tus propias notas. Hace meses que no lees esta nota.
Escribe UNA pregunta corta, en español, que la nota responda, como la escribirías en un buscador.

{style}

La pregunta debe entenderse sin ver la nota: nada de «según el texto» ni «esta nota».
Pregunta por el contenido, nunca por fechas de creación, etiquetas u otros metadatos.
Si la nota no contiene nada que alguien querría buscar, deja question vacía.
En answer pon la respuesta en una frase corta.

Nota:
{passage}"""

STYLE = {
    "identifier": "Usa un nombre exacto que salga en la nota: una herramienta, un servicio, "
    "un comando, un producto o una persona.",
    "semantic": "Describe el problema o la necesidad con palabras corrientes. NO uses nombres "
    "propios ni palabras importantes de la nota: busca sinónimos o da un rodeo.",
}
REWRITE = "\n\nTu versión anterior era: {question}\nEscríbela sin usar estas palabras: {words}"
QUESTION_SCHEMA = {
    "type": "object",
    "properties": {"question": {"type": "string"}, "answer": {"type": "string"}},
    "required": ["question", "answer"],
}

JUDGE = """Pregunta: {question}

Di qué notas contienen la respuesta. Que traten del mismo tema no basta.
Devuelve sus números en notes; lista vacía si ninguna.

{passages}"""
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"notes": {"type": "array", "items": {"type": "integer"}}},
    "required": ["notes"],
}


def ollama_generate(client, model: str = MODEL, num_ctx: int = 16384) -> Generate:
    def generate(prompt: str, schema: dict) -> dict:
        for _ in range(2):
            r = client.chat(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                format=schema,
                think=THINK,
                options={"temperature": 0, "num_ctx": num_ctx},
            )
            try:
                data = json.loads(r.message.content)
            except (json.JSONDecodeError, TypeError):
                continue
            if isinstance(data, dict):
                return data
        return {}

    return generate


# ---------------------------------------------------------------- overlap


def content_words(text: str) -> set[str]:
    return {w for w in rt.tokenize(text) if len(w) >= 4 and w not in STOP}


def shared_words(question: str, note: str) -> set[str]:
    return content_words(question) & content_words(note)


def overlap(question: str, note: str) -> float:
    """Share of the question's content words that also appear in the note."""
    words = content_words(question)
    return len(words & content_words(note)) / len(words) if words else 0.0


# ---------------------------------------------------------------- prepare


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def ask_question(kind: str, passage: str, generate: Generate) -> dict | None:
    prompt = ASK.format(style=STYLE[kind], passage=passage)
    best = None
    extra = ""
    for _ in range(1 + (REWRITES if kind == "semantic" else 0)):
        data = generate(prompt + extra, QUESTION_SCHEMA)
        question = str(data.get("question") or "").strip()
        if not question:
            break
        share = overlap(question, passage)
        if best is None or share < best["overlap"]:
            best = {
                "question": question,
                "answer": str(data.get("answer") or "").strip(),
                "overlap": share,
            }
        if share <= MAX_OVERLAP:
            break
        words = ", ".join(sorted(shared_words(question, passage)))
        extra = REWRITE.format(question=question, words=words)
    return best


def suggest(question: str, items: list[tuple[str, str]], generate: Generate) -> list[str]:
    passages = "\n\n".join(f"[{i}] {text}" for i, (_, text) in enumerate(items, start=1))
    data = generate(JUDGE.format(question=question, passages=passages), JUDGE_SCHEMA)
    marks = data.get("notes")
    marks = marks if isinstance(marks, list) else []
    return [doc for i, (doc, _) in enumerate(items, start=1) if i in marks]


def sources(docs: dict[str, str], used: set[str], seed: int = 30) -> list[tuple[str, str]]:
    """One random passage per unused note, in random order."""
    rng = random.Random(seed)
    out = []
    for doc in sorted(docs):
        passages = [c.text for c in rt.chunk(doc, docs[doc]) if len(c.text.split()) >= MIN_WORDS]
        if passages:
            out.append((doc, rng.choice(passages)))
    rng.shuffle(out)
    return [s for s in out if s[0] not in used]


def prepare(
    need: dict[str, int], docs: dict[str, str], pool: Callable, generate: Generate, path: Path
) -> int:
    """Write `need` new proposals per type to `path`. Returns how many were made."""
    todo = [k for i in range(max(need.values(), default=0)) for k in need if i < need[k]]
    if not todo:
        return 0
    queue = iter(sources(docs, {p["source"] for p in read_jsonl(path)}))
    number, made, start = len(read_jsonl(path)), 0, time.monotonic()
    for kind in todo:
        for doc, passage in queue:
            q = ask_question(kind, passage, generate)
            if q is None:
                continue
            items = pool(q["question"], random.Random(q["question"]))
            if doc not in {d for d, _ in items}:
                items.append((doc, passage))
                random.Random(doc).shuffle(items)
            yes = set(suggest(q["question"], items, generate)) | {doc}
            number, made = number + 1, made + 1
            row = {"id": f"p{number:03}", "type": kind, "source": doc, **q}
            append(path, row | {"items": items, "suggested": sorted(yes)})
            minutes = (time.monotonic() - start) / 60
            left = minutes / made * (len(todo) - made)
            print(f"  {made} de {len(todo)} (quedan unos {math.ceil(left)} min)", flush=True)
            break
        else:
            break
    return made


# ---------------------------------------------------------------- review


def confirm(items: list, suggested: list[str], docs: dict, choose: Callable, ask: Callable):
    """The notes that answer: Enter keeps the suggestion. An empty list discards."""
    items = sorted(items, key=lambda it: it[0] not in suggested)  # stable: the rest stay shuffled
    print("\nNotas que parecen responder:")
    for i, (doc, text) in enumerate(items, start=1):
        if i == len(suggested) + 1:
            print("\nOtras notas encontradas:")
        print(f"[{i}] {doc}")
        if doc in suggested:
            print(f"    {' '.join(text.split()[:50])}")
    while True:
        raw = ask(
            "\nIntro = correcto, números = las que responden de verdad (ej. 1 3), "
            "v = ver los textos o buscar por nombre, x = descartar: "
        ).strip()
        if not raw:
            return list(suggested)
        if raw.lower() == "x":
            return []
        if raw.lower() == "v":
            return choose(items, docs, ask)
        parts = raw.replace(",", " ").split()
        if parts and all(p.isdecimal() and 1 <= int(p) <= len(items) for p in parts):
            return [items[i][0] for i in sorted({int(p) - 1 for p in parts})]
        print("No lo he entendido.")


def review(p: dict, docs: dict, pool: Callable, choose: Callable, ask: Callable) -> dict | None:
    """The question row to save, or None if discarded. Raises EOFError to stop."""
    print(f"\n«{p['question']}»\nRespuesta según la nota: {p['answer']}")
    while True:
        raw = ask("Intro = vale, e = cambiarla, x = descartar, p = escribir la mía, s = salir: ")
        raw = raw.strip().lower()
        if raw in ("", "e", "x", "p", "s"):
            break
        print("No lo he entendido.")
    if raw == "s":
        raise EOFError
    if raw == "x":
        return None
    question, items, suggested = p["question"], [tuple(i) for i in p["items"]], p["suggested"]
    origin = {"": "proposed", "e": "edited", "p": "own"}[raw]
    if raw:
        question = ask("Tu pregunta: ").strip()
        if not question:
            return None
        found = pool(question, random.Random(question))
        if raw == "p":
            relevant = choose(found, docs, ask)
        else:
            known = {d for d, _ in found}
            items = found + [i for i in items if i[0] in suggested and i[0] not in known]
            relevant = confirm(items, suggested, docs, choose, ask)
    else:
        relevant = confirm(items, suggested, docs, choose, ask)
    if not relevant:
        return None
    changed = origin != "own" and set(relevant) != set(suggested)
    return {
        "question": question,
        "relevant_docs": relevant,
        "origin": origin,
        "notes_changed": changed,
    }
