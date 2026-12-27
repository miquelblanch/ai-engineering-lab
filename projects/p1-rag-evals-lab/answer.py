"""Answer generator: the "G" of the RAG, so P1 has real answers to evaluate.

For each question: BM25 + dense + RRF (exactly as eval_rerank.py), the top 5
documents with their 3 best chunks each (CHUNKS_PER_DOC), and one call to
gpt-6-luna that must answer from those passages only. Written by hand,
without a framework:

    retrieve_contexts()  question -> 5 passages, built once for all questions
    build_prompt()       question + 5 numbered passages
    Answerer             one Responses API call per question, cached on disk,
                         with tokens, latency and cost of each call

Exercise 2 of the DeepEval course. It writes two files to runs/ (gitignored):
a JSONL with everything (question, passages, answer, golden answer, cost),
which the next exercises load as test cases, and a Markdown table to label
each answer by hand as correct or wrong.

    --dry-run   free: picks the questions and shows their passages, no API calls.
    --chunks-per-doc 1   one chunk per document (the one the reranker reads):
                         the setup of exercises 2 to 6 and the ex07 baseline.

Why 3 chunks by default: on the 80 golden questions that did not shape the
change (exercise 7, --set holdout), going from 1 to 3 chunks per document took
contextual recall from 0.78 to 0.93 and passed cases from 63/80 to 74/80, with
the gain in all three corpora. It roughly doubles the input tokens per answer.

Run from the repo root (load the key first with lab-openai):
    uv run python projects/p1-rag-evals-lab/answer.py --dry-run
    uv run python projects/p1-rag-evals-lab/answer.py
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import golden_set as gs  # noqa: E402
import rerank as rr  # noqa: E402
import retrieval as rt  # noqa: E402

DEFAULT_MODEL = "gpt-6-luna"
DEFAULT_EFFORT = "low"
TOP_K = 5
CHUNKS_PER_DOC = 3  # 1 reproduces exercises 2-6 and the ex07 baseline
RUNS = HERE / "runs"

# Default questions: q001 and q083 (known cases), then the first 3 other
# identifier questions and the first 5 semantic ones. Fixed, so every run
# answers the same 10 questions.
ALWAYS = ["q001", "q083"]

SYSTEM = (
    "You answer questions about self-hosted software (Traefik, Immich, Home Assistant) "
    "using ONLY the numbered documentation passages you are given.\n"
    "- Answer in 1-3 sentences, in English.\n"
    "- Use only facts stated in the passages. Do not add anything from memory.\n"
    "- Cite the passages you used as [1], [2], ...\n"
    "- If the passages do not contain the answer, reply exactly: "
    '"I don\'t know based on the provided documentation."'
)


def pick(questions: Sequence[gs.Question], ids: list[str] | None) -> list[gs.Question]:
    if ids:
        return [q for q in questions if q.id in ids]
    chosen = [q for q in questions if q.id in ALWAYS]
    chosen += [q for q in questions if q.type == "identifier" and q.id not in ALWAYS][:3]
    chosen += [q for q in questions if q.type == "semantic" and q.id not in ALWAYS][:5]
    return sorted(chosen, key=lambda q: q.id)


def retrieve_contexts(
    questions: Sequence[gs.Question],
    k: int = TOP_K,
    depth: int = 20,
    emb_model: str = "bge-m3",
    ollama_url: str = "http://localhost:11434",
    chunks_per_doc: int | None = None,
    skip_code: bool = False,
) -> dict[str, list[rr.Candidate]]:
    """The RRF top-k documents per question, `chunks_per_doc` passages each."""
    chunks_per_doc = chunks_per_doc or CHUNKS_PER_DOC
    chunks = rt.chunk_corpus(rt.load_corpus(), skip_code=skip_code)
    bm25 = rt.BM25(chunks)
    print("embedding the corpus (cached after the first run)...", file=sys.stderr)
    embedder = rt.ollama_embedder(emb_model, ollama_url)
    dense = rt.DenseIndex(
        chunks,
        embedder,
        rt.DEFAULT_CACHE / f"embeddings-{emb_model}.npz",
        rt.query_prefix(emb_model),
    )
    out = {}
    for q in questions:
        hits = [bm25.search(q.question), dense.search(q.question)]
        top = rt.rrf([rt.to_doc_ranking(h, depth) for h in hits])[:k]
        if chunks_per_doc == 1:
            out[q.id] = rr.representative_chunks(hits, top)
        else:
            out[q.id] = top_chunks_per_doc(hits, top, chunks_per_doc)
    return out


def top_chunks_per_doc(hits, docs: Sequence[str], n: int) -> list[rr.Candidate]:
    """Up to `n` chunks for each document, in RRF document order.

    A chunk's rank is its best position in any retriever (as in
    `rerank.representative_chunks`), so n=1 gives the same chunk. Inside a
    document the chunks keep their order in the file, so the passage reads
    like the original. Fixes the q083 case: right document, wrong chunk.
    """
    best: dict[tuple[str, int], tuple[int, object]] = {}
    wanted = set(docs)
    for h in hits:
        for pos, (c, _) in enumerate(h):
            key = (c.doc, c.n)
            if c.doc in wanted and (key not in best or pos < best[key][0]):
                best[key] = (pos, c)
    out = []
    for d in docs:
        ranked = sorted((v for (doc, _), v in best.items() if doc == d), key=lambda v: v[0])
        chosen = sorted((c for _, c in ranked[:n]), key=lambda c: c.n)
        out += [rr.Candidate(d, c.text) for c in chosen] or [rr.Candidate(d, "")]
    return out


def build_prompt(question: str, passages: Sequence[rr.Candidate]) -> str:
    blocks = [f"[{i}] ({p.doc})\n{p.text.strip()}" for i, p in enumerate(passages, 1)]
    return "Passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


class Answerer:
    """One OpenAI Responses API call per question, answers cached by prompt hash.

    Same caching idea as the reranker: a JSONL file, one line per paid call,
    so a rerun reproduces the answers for free and a crash doesn't pay twice.
    `client` is an `openai.OpenAI()` (or a fake with `responses.create` in tests).
    """

    def __init__(self, client, model=DEFAULT_MODEL, effort=DEFAULT_EFFORT, cache=None):
        if model not in rr.PRICES_USD or rr.provider_of(model) != "openai":
            raise ValueError(f"{model}: answer.py only calls OpenAI models with a known price")
        self.client, self.model, self.effort, self.cache = client, model, effort, cache
        self._stored: dict[str, dict] = {}
        if cache and cache.is_file():
            for line in cache.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entry = json.loads(line)
                    self._stored[entry["key"]] = entry

    def key(self, prompt: str) -> str:
        raw = json.dumps([self.model, self.effort, SYSTEM, prompt])
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def answer(self, prompt: str) -> dict:
        k = self.key(prompt)
        if k in self._stored:
            return {**self._stored[k], "cached": True}
        start = time.perf_counter()
        r = self.client.responses.create(
            model=self.model,
            instructions=SYSTEM,
            input=prompt,
            max_output_tokens=2048,
            reasoning={"effort": self.effort},
        )
        entry = {
            "key": k,
            "model": self.model,
            "answer": (r.output_text or "").strip(),
            "status": r.status,
            "input_tokens": r.usage.input_tokens,
            "output_tokens": r.usage.output_tokens,
            "latency_s": round(time.perf_counter() - start, 3),
        }
        self._stored[k] = entry
        if self.cache:
            self.cache.parent.mkdir(parents=True, exist_ok=True)
            with self.cache.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        return {**entry, "cached": False}


def label_table(rows: list[dict]) -> str:
    """Markdown for hand labelling: fill the last column with ok / wrong."""

    def cell(text: str) -> str:
        return " ".join(text.split()).replace("|", "\\|")

    lines = [
        "| id | type | question | golden answer | generated answer | my label |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['id']} | {r['type']} | {cell(r['question'])} | {cell(r['golden_answer'])} "
            f"| {cell(r['answer'])} |  |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--ids", help="comma-separated question ids, e.g. q001,q083")
    p.add_argument("--k", type=int, default=TOP_K)
    p.add_argument("--chunks-per-doc", type=int, default=CHUNKS_PER_DOC)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--effort", default=DEFAULT_EFFORT, choices=["none", "low", "medium", "high"])
    p.add_argument("--eur-per-usd", type=float, default=0.86)
    p.add_argument("--no-cache", action="store_true")
    args = p.parse_args()

    questions = pick(gs.load(), args.ids.split(",") if args.ids else None)
    contexts = retrieve_contexts(questions, args.k, chunks_per_doc=args.chunks_per_doc)
    if args.dry_run:
        for q in questions:
            print(f"\n=== {q.id} ({q.type}) {q.question}")
            for i, c in enumerate(contexts[q.id], 1):
                mark = "*" if c.doc in q.relevant_docs else " "
                print(f"  {mark}{i}. {c.doc}")
        print("\n* = document the golden set marks as relevant.")
        print("Dry run: no API calls. Write your prediction, then run without --dry-run.")
        return

    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set: run lab-openai first")
    import openai

    cache = None if args.no_cache else rt.DEFAULT_CACHE / "answers.jsonl"
    answerer = Answerer(openai.OpenAI(), args.model, args.effort, cache)
    price_in, price_out = rr.PRICES_USD[args.model]
    rows, spent = [], 0.0
    for q in questions:
        passages = contexts[q.id]
        res = answerer.answer(build_prompt(q.question, passages))
        cost = (res["input_tokens"] * price_in + res["output_tokens"] * price_out) / 1e6
        if not res["cached"]:
            spent += cost * args.eur_per_usd
        rows.append(
            {
                "id": q.id,
                "type": q.type,
                "question": q.question,
                "golden_answer": q.answer,
                "relevant_docs": q.relevant_docs,
                "retrieval_context": [c.text for c in passages],
                "retrieved_docs": [c.doc for c in passages],
                "answer": res["answer"],
                "status": res["status"],
                "cost_eur": round(cost * args.eur_per_usd, 6),
                "latency_s": res["latency_s"],
                "cached": res["cached"],
            }
        )
        print(f"{q.id}: {res['answer'][:100]}", file=sys.stderr)

    RUNS.mkdir(exist_ok=True)
    stamp = f"{dt.datetime.now():%Y%m%d-%H%M%S}"
    out = RUNS / f"answers-{stamp}.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    table = RUNS / f"answers-{stamp}.md"
    table.write_text(label_table(rows), encoding="utf-8")

    print("\n" + label_table(rows))
    print(f"Spent in this run: {spent:.4f} EUR (cached answers are free).")
    print(f"Answers: {out.relative_to(rt.REPO_ROOT)}")
    print(f"Table to label by hand: {table.relative_to(rt.REPO_ROOT)}")


if __name__ == "__main__":
    main()
