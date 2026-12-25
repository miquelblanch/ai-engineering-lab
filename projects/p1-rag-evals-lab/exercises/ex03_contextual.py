"""Exercise 3 of the DeepEval course: contextual precision and recall vs MRR.

For a handful of golden-set questions, build the context a RAG system would
pass to the generator (the RRF top 5 documents, one chunk each, the same
chunk the reranker reads) and score it twice with gpt-6-luna as judge:

    contextual precision  are the useful chunks at the top of the list?
    contextual recall     does the context hold everything in the golden answer?

Next to each score it prints the reciprocal rank from the first retrieval run
(document level, labels from the golden set), so the LLM metric can be
compared with the hand-labelled one.

    --dry-run   free: picks the questions and shows the context, no API calls.
                Use it to write your prediction first.

Questions picked by default (fixed, so every run uses the same ones): the
first two with RR 1, the first two with RR 0.5, the one with the lowest RR
that still has a relevant document in the top 5, and q083 (right document,
wrong chunk in the reranker run). --ids q001,q002 picks them by hand.

Run from the repo root:
    uv run python projects/p1-rag-evals-lab/exercises/ex03_contextual.py --dry-run
    uv run python projects/p1-rag-evals-lab/exercises/ex03_contextual.py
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

import golden_set as gs  # noqa: E402
import rerank as rr  # noqa: E402
import retrieval as rt  # noqa: E402

RUNS = P1 / "runs"
ALWAYS = ["q083"]


def contexts(questions, k: int, depth: int, emb_model: str, ollama_url: str) -> list[dict]:
    """RRF ranking and the top-k context for every question, as in eval_rerank.py."""
    chunks = rt.chunk_corpus(rt.load_corpus())
    bm25 = rt.BM25(chunks)
    print("embedding the corpus (cached after the first run)...", file=sys.stderr)
    embedder = rt.ollama_embedder(emb_model, ollama_url)
    dense = rt.DenseIndex(
        chunks,
        embedder,
        rt.DEFAULT_CACHE / f"embeddings-{emb_model}.npz",
        rt.query_prefix(emb_model),
    )
    out = []
    for q in questions:
        hits = [bm25.search(q.question), dense.search(q.question)]
        ranking = rt.rrf([rt.to_doc_ranking(h, depth) for h in hits])
        first = next((i for i, d in enumerate(ranking, 1) if d in q.relevant_docs), None)
        top = ranking[:k]
        out.append(
            {
                "q": q,
                "rr": 1 / first if first else 0.0,
                "relevant_at": [i for i, d in enumerate(top, 1) if d in q.relevant_docs],
                "context": rr.representative_chunks(hits, top),
            }
        )
    return out


def pick(items: list[dict], ids: list[str] | None) -> list[dict]:
    if ids:
        return [it for it in items if it["q"].id in ids]
    chosen = [it for it in items if it["rr"] == 1][:2]
    chosen += [it for it in items if it["rr"] == 0.5][:2]
    low = [it for it in items if 0 < it["rr"] < 0.5 and it["relevant_at"]]
    chosen += sorted(low, key=lambda it: it["rr"])[:1]
    chosen += [it for it in items if it["q"].id in ALWAYS and it not in chosen]
    return chosen


def show(item: dict) -> None:
    q = item["q"]
    print(f"\n=== {q.id} ({q.type})  RR {item['rr']:.2f}  relevant docs at: {item['relevant_at']}")
    print(f"Q: {q.question}")
    print(f"Golden answer: {q.answer}")
    for i, c in enumerate(item["context"], 1):
        mark = "*" if c.doc in q.relevant_docs else " "
        snippet = " ".join(c.text.split())[:160]
        print(f"  {mark}{i}. {c.doc}\n      {snippet}...")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--ids", help="comma-separated question ids, e.g. q001,q083")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--depth", type=int, default=20)
    p.add_argument("--judge", default="gpt-6-luna")
    p.add_argument("--emb-model", default="bge-m3")
    p.add_argument("--ollama-url", default="http://localhost:11434")
    args = p.parse_args()

    ids = args.ids.split(",") if args.ids else None
    items = pick(contexts(gs.load(), args.k, args.depth, args.emb_model, args.ollama_url), ids)
    for it in items:
        show(it)
    if args.dry_run:
        print("\nDry run: no API calls. Write your prediction, then run without --dry-run.")
        return

    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    from deepeval.metrics import ContextualPrecisionMetric, ContextualRecallMetric
    from deepeval.models import OpenAIModel
    from deepeval.test_case import LLMTestCase

    judge = OpenAIModel(model=args.judge)
    rows, cost = [], 0.0
    for it in items:
        q = it["q"]
        case = LLMTestCase(
            input=q.question,
            expected_output=q.answer,
            retrieval_context=[c.text for c in it["context"]],
        )
        prec = ContextualPrecisionMetric(model=judge, async_mode=False)
        rec = ContextualRecallMetric(model=judge, async_mode=False)
        prec.measure(case)
        rec.measure(case)
        cost += (prec.evaluation_cost or 0) + (rec.evaluation_cost or 0)
        rows.append(
            {
                "id": q.id,
                "type": q.type,
                "rr": it["rr"],
                "golden_relevant_at": it["relevant_at"],
                "judge_useful_at": [
                    i for i, v in enumerate(prec.verdicts, 1) if v.verdict.strip().lower() == "yes"
                ],
                "contextual_precision": prec.score,
                "contextual_recall": rec.score,
                "precision_reason": prec.reason,
                "recall_reason": rec.reason,
                "recall_verdicts": [
                    {"verdict": v.verdict, "reason": v.reason} for v in rec.verdicts
                ],
            }
        )
        print(f"{q.id}: precision {prec.score:.2f}  recall {rec.score:.2f}", file=sys.stderr)

    print(
        "\n| question | type | RR (golden) | relevant at (golden) | useful at (judge) "
        "| contextual precision | contextual recall |"
    )
    print("|---|---|---:|---|---|---:|---:|")
    for r in rows:
        print(
            f"| {r['id']} | {r['type']} | {r['rr']:.2f} | {r['golden_relevant_at']} "
            f"| {r['judge_useful_at']} | {r['contextual_precision']:.2f} "
            f"| {r['contextual_recall']:.2f} |"
        )
    for r in rows:
        print(f"\n{r['id']}\n  precision: {r['precision_reason']}\n  recall: {r['recall_reason']}")

    RUNS.mkdir(exist_ok=True)
    out = RUNS / f"ex03-contextual-{dt.datetime.now():%Y%m%d-%H%M%S}.json"
    data = {"judge": args.judge, "k": args.k, "cost_usd": cost, "questions": rows}
    out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"\nJudge cost: {cost:.4f} USD. Full results: {out.relative_to(rt.REPO_ROOT)}")


if __name__ == "__main__":
    main()
