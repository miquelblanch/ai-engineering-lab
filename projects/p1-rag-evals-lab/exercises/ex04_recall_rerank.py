"""Exercise 4 of the DeepEval course: contextual recall, RRF vs reranker, and q083.

Same six questions as exercise 3. Each one gets ContextualRecallMetric
(gpt-6-luna as judge) on three contexts of 5 passages:

    rrf        the RRF top 5 documents, one chunk each (exercise 3's context)
    rerank     the top 5 after the LLM reranker reorders the RRF top 20
    evidence   the RRF top 5, but each relevant document shows the chunk that
               holds the golden `evidence` text instead of its best-ranked one

"evidence" answers the question from the reranker run: q083 had the right
document but the wrong chunk. Would sending the right chunk have fixed it?

The reranker uses its own cache (data/cache/rerank.jsonl), so if you already
ran eval_rerank.py with gpt-6-luna, effort low, the reranking is free.

    --dry-run   free: shows the documents of the three contexts (the rerank one
                only if it is already cached) and which chunk changes.

Run from the repo root (load the key first with lab-openai):
    uv run python projects/p1-rag-evals-lab/exercises/ex04_recall_rerank.py --dry-run
    uv run python projects/p1-rag-evals-lab/exercises/ex04_recall_rerank.py
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
P1 = HERE.parent
sys.path.insert(0, str(P1))
sys.path.insert(0, str(HERE))

import eval_rerank as er  # noqa: E402
import ex03_contextual as ex3  # noqa: E402
import rerank as rr  # noqa: E402
import retrieval as rt  # noqa: E402

RUNS = P1 / "runs"
K = 5
CONTEXTS = ["rrf", "rerank", "evidence"]


def squash(text: str) -> str:
    return " ".join(text.split()).lower()


def evidence_chunk(chunks, doc: str, evidence: str):
    """The first chunk of `doc` that contains the golden evidence, or None."""
    needle = squash(evidence)
    if not needle:
        return None
    return next((c for c in chunks if c.doc == doc and needle in squash(c.text)), None)


def with_evidence(context, relevant_docs, chunks, evidence: str):
    """`context` with each relevant document's passage swapped for its evidence chunk."""
    out, swapped = [], []
    for c in context:
        ev = evidence_chunk(chunks, c.doc, evidence) if c.doc in relevant_docs else None
        if ev is not None and ev.text != c.text:
            out.append(rr.Candidate(c.doc, ev.text))
            swapped.append(c.doc)
        else:
            out.append(c)
    return out, swapped


def build(questions, chunks, embedder, emb_model, depth):
    """Exercise 3's questions, with the RRF top 20 candidates and RR for each."""
    items = er.candidates_per_question(questions, chunks, embedder, emb_model, depth)
    for it in items:
        q, ranking = it["q"], it["rankings"]["rrf"]
        first = next((i for i, d in enumerate(ranking, 1) if d in q.relevant_docs), None)
        it["rr"] = 1 / first if first else 0.0
        it["relevant_at"] = [i for i, d in enumerate(ranking[:K], 1) if d in q.relevant_docs]
    return items


def reranked_top(it, reranker, allow_calls: bool):
    """Top-K candidates after reranking, or None when not cached and calls are off."""
    cands = it["candidates"]
    if not allow_calls:
        key = reranker.key(rr.build_prompt(it["q"].question, cands))
        if key not in reranker._stored:
            return None
    by_doc = {c.doc: c for c in cands}
    order = reranker.rerank(it["q"].question, cands).order
    return [by_doc[d] for d in order[:K]]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--ids", help="comma-separated question ids, e.g. q001,q083")
    p.add_argument("--depth", type=int, default=20)
    p.add_argument("--judge", default="gpt-6-luna")
    p.add_argument("--rerank-model", default="gpt-6-luna")
    p.add_argument("--rerank-effort", default="low")
    p.add_argument("--emb-model", default="bge-m3")
    p.add_argument("--ollama-url", default="http://localhost:11434")
    args = p.parse_args()

    chunks = rt.chunk_corpus(rt.load_corpus())
    embedder = rt.ollama_embedder(args.emb_model, args.ollama_url)
    items = build(ex3.gs.load(), chunks, embedder, args.emb_model, args.depth)
    items = ex3.pick(items, args.ids.split(",") if args.ids else None)

    client = None if args.dry_run else er.make_client(args.rerank_model)
    reranker = rr.LLMReranker(
        client, args.rerank_model, args.rerank_effort, rt.DEFAULT_CACHE / "rerank.jsonl"
    )
    for it in items:
        q = it["q"]
        it["ctx"] = {"rrf": it["candidates"][:K]}
        it["ctx"]["rerank"] = reranked_top(it, reranker, allow_calls=not args.dry_run)
        it["ctx"]["evidence"], it["swapped"] = with_evidence(
            it["ctx"]["rrf"], q.relevant_docs, chunks, q.evidence
        )

    if args.dry_run:
        for it in items:
            q = it["q"]
            print(f"\n=== {q.id} ({q.type})  RR {it['rr']:.2f}  {q.question}")
            print(f"Golden answer: {q.answer}")
            for name in ("rrf", "rerank"):
                ctx = it["ctx"][name]
                if ctx is None:
                    print(f"  {name}: (not in the rerank cache: costs one call)")
                    continue
                docs = [("*" if c.doc in q.relevant_docs else " ") + c.doc for c in ctx]
                print(f"  {name}:\n    " + "\n    ".join(docs))
            if it["swapped"]:
                for c in it["ctx"]["evidence"]:
                    if c.doc in it["swapped"]:
                        snippet = " ".join(c.text.split())[:200]
                        print(f"  evidence: swaps the chunk of {c.doc}\n    {snippet}...")
            else:
                print(
                    "  evidence: same as rrf (no relevant document in the top 5 needs another chunk)"
                )
        print("\n* = document the golden set marks as relevant.")
        print("Dry run: no API calls. Write your prediction, then run without --dry-run.")
        return

    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    from deepeval.metrics import ContextualRecallMetric
    from deepeval.models import OpenAIModel
    from deepeval.test_case import LLMTestCase

    judge = OpenAIModel(model=args.judge)
    rows, cost, scores = [], 0.0, {}
    for it in items:
        q = it["q"]
        row = {"id": q.id, "type": q.type, "rr": it["rr"], "swapped": it["swapped"]}
        for name in CONTEXTS:
            ctx = it["ctx"][name]
            if name == "evidence" and not it["swapped"]:
                row[name] = row["rrf"]
                continue
            key = tuple(c.text for c in ctx)
            if key not in scores:
                metric = ContextualRecallMetric(model=judge, async_mode=False)
                metric.measure(
                    LLMTestCase(
                        input=q.question,
                        expected_output=q.answer,
                        retrieval_context=list(key),
                    )
                )
                cost += metric.evaluation_cost or 0
                scores[key] = {"score": metric.score, "reason": metric.reason}
            row[name] = {**scores[key], "docs": [c.doc for c in ctx]}
        rows.append(row)
        print(
            f"{q.id}: " + "  ".join(f"{n} {row[n]['score']:.2f}" for n in CONTEXTS),
            file=sys.stderr,
        )

    print("\n| question | RR | recall RRF | recall rerank | recall RRF + evidence chunk |")
    print("|---|---:|---:|---:|---:|")
    for r in rows:
        ev = f"{r['evidence']['score']:.2f}" if r["swapped"] else "(same)"
        print(
            f"| {r['id']} | {r['rr']:.2f} | {r['rrf']['score']:.2f} "
            f"| {r['rerank']['score']:.2f} | {ev} |"
        )
    for r in rows:
        moved = set(r["rerank"]["docs"]) ^ set(r["rrf"]["docs"])
        print(f"\n{r['id']}")
        print(f"  rerank changes the top 5: {'yes' if moved else 'no (only the order)'}")
        for name in CONTEXTS:
            if name == "evidence" and not r["swapped"]:
                continue
            print(f"  {name}: {r[name]['reason']}")

    RUNS.mkdir(exist_ok=True)
    out = RUNS / f"ex04-recall-rerank-{dt.datetime.now():%Y%m%d-%H%M%S}.json"
    data = {"judge": args.judge, "rerank_model": args.rerank_model, "cost_usd": cost, "rows": rows}
    out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"\nJudge cost: {cost:.4f} USD. Full results: {out.relative_to(rt.REPO_ROOT)}")


if __name__ == "__main__":
    main()
