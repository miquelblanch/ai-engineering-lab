"""Is a private chat on my own machine good enough? A small, blind test.

gpt-6-luna (API) against a local Ollama model, both with reasoning effort
"low", on 14 questions:

    10 rag    golden-set questions with the same retrieved passages as answer.py
              (top 5 documents, 3 chunks each): the model has to read ~15 passages
     4 chat   everyday requests in Spanish with no documents, to separate the
              time spent reading context from the time spent answering

    --dry-run   free: retrieves the passages and shows their size.
    (no flag)   answers everything, streaming, and measures the seconds until the
                first visible word (reasoning is not visible), the total seconds
                and the memory the local model takes. Every answer is saved as it
                arrives: run the same command again to resume.
    --vote      shows the answers in pairs, in random order and without names,
                and asks which one I prefer. The names appear only at the end.

There is no LLM judge: the question is whether *I* would use it. 14 questions
give a first impression, not a proof that one model is better.

Only public documentation and made-up text is sent to the API. Run from the
repo root, with nothing else using Ollama (load the key first with lab-openai):
    uv run python projects/p1-rag-evals-lab/chat_compare.py --dry-run
    uv run python projects/p1-rag-evals-lab/chat_compare.py
    uv run python projects/p1-rag-evals-lab/chat_compare.py --vote
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
import urllib.request
from collections.abc import Callable, Iterable
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import answer as an  # noqa: E402
import golden_set as gs  # noqa: E402
import rerank as rr  # noqa: E402

API_MODEL = "gpt-6-luna"
LOCAL_MODEL = "muse-glimmer-1.5:30b"
EFFORT = "low"
MAX_TOKENS = 4096  # reasoning + answer, same limit for both
NUM_CTX = 16384  # Ollama silently cuts longer prompts; the longest is ~10k tokens
RUNS = HERE / "runs"

# Phrased like a user, spread over the three corpora.
RAG_IDS = "q028 q033 q053 q057 q058 q065 q084 q087 q092 q096".split()

CHAT_SYSTEM = (
    "You are a helpful assistant. Answer in the language of the user, "
    "directly and in at most 150 words."
)
CHAT = {
    "c1": "Escribe un correo breve y cordial para pasar una reunión del martes al jueves, "
    "a la misma hora.",
    "c2": "Explícame qué es un índice invertido, con un ejemplo.",
    "c3": "Un contenedor Docker se reinicia solo cada pocos minutos. Dime los 3 primeros "
    "comandos que ejecutarías y qué buscarías en cada uno.",
    "c4": "Resume esta nota en 3 viñetas y saca las tareas pendientes:\n\n"
    "Revisión del servidor de casa. El disco de copias está al 82 % y crece unos 3 puntos al "
    "mes, así que antes del verano habrá que ampliarlo o borrar copias antiguas. La copia del "
    "domingo falló porque el disco externo estaba desconectado; la del lunes fue bien. He "
    "actualizado el proxy y funciona, pero falta renovar el certificado del dominio antiguo. "
    "El consumo eléctrico ha bajado desde que apago el segundo equipo por la noche. Falta "
    "probar que las copias se pueden restaurar.",
}


def build_items(questions: list[gs.Question], contexts: dict) -> list[dict]:
    items = [
        {
            "id": q.id,
            "kind": "rag",
            "question": q.question,
            "reference": q.answer,
            "system": an.SYSTEM,
            "prompt": an.build_prompt(q.question, contexts[q.id]),
        }
        for q in questions
    ]
    items += [
        {"id": i, "kind": "chat", "question": t, "system": CHAT_SYSTEM, "prompt": t}
        for i, t in CHAT.items()
    ]
    return items


# ---------------------------------------------------------------- models


def ask_api(client, item: dict, model: str = API_MODEL, clock=time.perf_counter) -> dict:
    """One streamed Responses API call, timed from the request."""
    start, first, text, usage, status = clock(), None, [], None, "incomplete"
    stream = client.responses.create(
        model=model,
        instructions=item["system"],
        input=item["prompt"],
        max_output_tokens=MAX_TOKENS,
        reasoning={"effort": EFFORT},
        stream=True,
    )
    for event in stream:
        if event.type == "response.output_text.delta":
            if first is None and event.delta.strip():
                first = clock() - start
            text.append(event.delta)
        elif event.type in ("response.completed", "response.incomplete", "response.failed"):
            usage, status = event.response.usage, event.response.status
        elif event.type == "error":
            raise RuntimeError(f"{item['id']}: {event.message}")
    return {
        "answer": "".join(text).strip(),
        "first_word_s": first,
        "total_s": clock() - start,
        "input_tokens": usage.input_tokens if usage else 0,
        "output_tokens": usage.output_tokens if usage else 0,
        "complete": status == "completed",
    }


def ollama_post(url: str, path: str, body: dict) -> Iterable[dict]:
    req = urllib.request.Request(
        f"{url}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            if line.strip():
                yield json.loads(line)


def ask_local(
    post: Callable[[str, dict], Iterable[dict]], item: dict, model: str, clock=time.perf_counter
) -> dict:
    """One streamed Ollama chat call, timed from the request."""
    start, first, text, last = clock(), None, [], {}
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": item["system"]},
            {"role": "user", "content": item["prompt"]},
        ],
        "think": EFFORT,
        "stream": True,
        "keep_alive": "30m",
        "options": {"num_ctx": NUM_CTX, "num_predict": MAX_TOKENS},
    }
    for chunk in post("/api/chat", body):
        if chunk.get("error"):
            raise RuntimeError(f"{item['id']}: {chunk['error']}")
        delta = chunk.get("message", {}).get("content", "")
        if first is None and delta.strip():
            first = clock() - start
        text.append(delta)
        last = chunk
    return {
        "answer": "".join(text).strip(),
        "first_word_s": first,
        "total_s": clock() - start,
        "input_tokens": last.get("prompt_eval_count", 0),
        "output_tokens": last.get("eval_count", 0),
        "read_s": last.get("prompt_eval_duration", 0) / 1e9,
        "complete": last.get("done_reason") == "stop",
    }


def check_effort(post, model: str) -> None:
    """Stop if the model has no EFFORT level: Ollama would silently use its default."""
    values = next(iter(post("/api/show", {"model": model}))).get("thinking", {}).get("values")
    if values is None:
        print(f"warning: Ollama does not list the reasoning levels of {model}", file=sys.stderr)
    elif EFFORT not in values:
        raise SystemExit(f"{model} has no {EFFORT!r} reasoning level, only {values}")


def cold_start(post, loaded: Callable[[], dict], model: str) -> float:
    """Unload the models, load the chat model again: the wait after a pause."""
    for m in ("bge-m3", model):
        list(post("/api/generate", {"model": m, "keep_alive": 0}))
    for _ in range(60):  # unloading is asynchronous
        if model not in loaded():
            break
        time.sleep(0.5)
    start = time.perf_counter()
    options = {"num_ctx": NUM_CTX}
    list(post("/api/generate", {"model": model, "keep_alive": "30m", "options": options}))
    return time.perf_counter() - start


def loaded_models(url: str) -> dict[str, float]:
    """Models in memory now, with their size in GB."""
    with urllib.request.urlopen(f"{url}/api/ps", timeout=30) as r:
        return {m["name"]: m.get("size", 0) / 1e9 for m in json.loads(r.read())["models"]}


# ---------------------------------------------------------------- files


def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def append(path: Path, row: dict) -> None:
    path.parent.mkdir(exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- results


def timing_table(rows: list[dict]) -> str:
    lines = [
        "| kind | model | n | first word (s), median | worst | total (s), median | worst |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for kind in ("chat", "rag"):
        for side in ("api", "local"):
            sel = [r for r in rows if r["kind"] == kind and r["side"] == side]
            if not sel:
                continue
            total = [r["total_s"] for r in sel]
            # No visible word at all: the wait was the whole call.
            first = [r["total_s"] if r["first_word_s"] is None else r["first_word_s"] for r in sel]
            lines.append(
                f"| {kind} | {sel[0]['model']} | {len(sel)} | {statistics.median(first):.1f} "
                f"| {max(first):.1f} | {statistics.median(total):.1f} | {max(total):.1f} |"
            )
    return "\n".join(lines)


def pairs(rows: list[dict], seed: int = 24) -> list[dict]:
    """Questions both models answered, shuffled; `order` says who is A and who is B."""
    by_id: dict[str, dict] = {}
    for r in rows:
        by_id.setdefault(r["id"], {})[r["side"]] = r
    rng = random.Random(seed)
    out = []
    for qid in sorted(q for q, sides in by_id.items() if len(sides) == 2):
        order = ["api", "local"]
        rng.shuffle(order)
        out.append({"id": qid, "order": order, **by_id[qid]})
    rng.shuffle(out)
    return out


def winner(vote: str, order: list[str]) -> str:
    """'api', 'local', 'tie' (both fine) or 'neither' (none is good enough)."""
    return {"a": order[0], "b": order[1], "t": "tie", "n": "neither"}[vote]


def vote_table(votes: list[dict]) -> str:
    lines = [
        "| kind | API better | local better | both fine | neither |",
        "|---|---:|---:|---:|---:|",
    ]
    for kind in ("chat", "rag"):
        sel = [v["winner"] for v in votes if v["kind"] == kind]
        counts = " | ".join(str(sel.count(w)) for w in ("api", "local", "tie", "neither"))
        lines.append(f"| {kind} | {counts} |")
    return "\n".join(lines)


def run_votes(rows: list[dict], path: Path, ask=input, show=print) -> list[dict]:
    votes = load_jsonl(path)
    done = {v["id"] for v in votes}
    todo = [p for p in pairs(rows) if p["id"] not in done]
    for i, p in enumerate(todo, 1):
        first, second = (p[s] for s in p["order"])
        show(f"\n{'=' * 78}\n[{i}/{len(todo)}] {first['question']}")
        if first.get("reference"):
            show(f"\nReference answer: {first['reference']}")
        show(f"\n--- A ---\n{first['answer'] or '(empty)'}")
        show(f"\n--- B ---\n{second['answer'] or '(empty)'}")
        vote = ""
        while vote not in ("a", "b", "t", "n"):
            vote = ask("\nBetter: a, b, t (both fine), n (neither is good enough): ")
            vote = vote.strip().lower()
        row = {"id": p["id"], "kind": first["kind"], "winner": winner(vote, p["order"])}
        append(path, row)
        votes.append(row)
    return votes


# ---------------------------------------------------------------- main


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--vote", action="store_true")
    p.add_argument("--local", default=LOCAL_MODEL)
    p.add_argument("--ollama-url", default="http://localhost:11434")
    args = p.parse_args()

    slug = "".join(ch if ch.isalnum() or ch in ".-" else "-" for ch in args.local)
    answers_file = RUNS / f"chat-compare-{slug}.jsonl"
    votes_file = RUNS / f"chat-compare-{slug}-votes.jsonl"
    rows = load_jsonl(answers_file)
    n_items = len(RAG_IDS) + len(CHAT)

    if args.vote:
        if len(pairs(rows)) < n_items:
            raise SystemExit("not every question has both answers: run without --vote first")
        votes = run_votes(rows, votes_file)
        print("\n" + vote_table(votes) + "\n\n" + timing_table(rows))
        return

    if not args.dry_run and not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set: run lab-openai first")

    questions = an.pick(gs.load(), RAG_IDS)
    items = build_items(questions, an.retrieve_contexts(questions, ollama_url=args.ollama_url))
    if args.dry_run:
        for it in items:
            print(f"{it['id']}  {it['kind']:4}  {len(it['prompt']):6} chars  {it['question'][:70]}")
        print("\nDry run: no answers generated.")
        return

    import openai

    client = openai.OpenAI()

    def post(path: str, body: dict) -> Iterable[dict]:
        return ollama_post(args.ollama_url, path, body)

    done = {(r["id"], r["side"]) for r in rows}
    if any((it["id"], "local") not in done for it in items):
        check_effort(post, args.local)
        print("loading the local model...", file=sys.stderr)
        cold = cold_start(post, lambda: loaded_models(args.ollama_url), args.local)
        print(f"Cold start of {args.local}: {cold:.1f} s")
    for i, it in enumerate(items, 1):
        for side, model in (("api", API_MODEL), ("local", args.local)):
            if (it["id"], side) in done:
                continue
            if side == "api":
                res = ask_api(client, it, model)
            else:
                res = ask_local(post, it, model)
            meta = {k: it[k] for k in ("id", "kind", "question", "reference") if k in it}
            row = {**meta, "side": side, "model": model, **res}
            append(answers_file, row)
            rows.append(row)
        print(f"{i}/{len(items)} {it['id']} done", file=sys.stderr)

    price_in, price_out = rr.PRICES_USD[API_MODEL]
    api = [r for r in rows if r["side"] == "api"]
    usd = sum(r["input_tokens"] * price_in + r["output_tokens"] * price_out for r in api) / 1e6
    print("\n" + timing_table(rows))
    mem = loaded_models(args.ollama_url).get(args.local)
    if mem:
        print(f"\nMemory of the local model: {mem:.1f} GB")
    reading = [r["read_s"] for r in rows if r["side"] == "local" and r["kind"] == "rag"]
    print(f"Local model, median time reading the passages: {statistics.median(reading):.1f} s")
    print(f"API cost of all answers: {usd:.4f} USD")
    cut = [f"{r['id']} ({r['model']})" for r in rows if not r["complete"]]
    if cut:
        print(f"Cut short (token limit or error): {', '.join(cut)}")
    print("\nNow vote blind: same command with --vote")


if __name__ == "__main__":
    main()
