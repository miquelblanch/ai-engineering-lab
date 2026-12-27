"""Cut documents at every `#`, or only at real headings?

Until 2026-12-27 `retrieval.chunk` took the `#` comments inside code blocks for headings,
so it left configuration examples in near-empty pieces. This measures the search with both cuts.
Without options it is free: no answers and no judge, only bge-m3 in Ollama.

The rule, written on 2026-12-26 before running this. The new cut corrects an error, so
it does not have to win, only not to lose:

    1. Free: with 3 chunks per document, the evidence must arrive in at least as many
       of the 80 holdout questions as now. If not, the old cut stays.
    2. Paid: answer those 80 with the new cut and score them with the P1 judge.
       It replaces the old one if at least as many answers pass.

Result: 67 against 67, then 66 answers against 65, so the new cut is the default.
MRR and recall@5 are reported for all 100 questions, but do not decide.

    uv run --group p1 python projects/p1-rag-evals-lab/compare_chunking.py
    uv run --group p1 python projects/p1-rag-evals-lab/compare_chunking.py --answers

`--answers` is step 2. It shares the caches of compare_chunks.py, so answers and scores
already obtained with 3 chunks are read back, not paid again. An interrupted run goes on
where it stopped.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "exercises"))

import answer as an  # noqa: E402
import chunks_needed as cn  # noqa: E402
import compare_chunks as cch  # noqa: E402
import eval_retrieval as ev  # noqa: E402
import ex07_dataset as ex7  # noqa: E402
import golden_set as gs  # noqa: E402
import judges as jd  # noqa: E402
import retrieval as rt  # noqa: E402
import trace_question as tq  # noqa: E402

CUTS = {"old": False, "new": True}  # name -> skip_code


def measure(questions, chunks, retrievers) -> list[dict]:
    """One row per question: does the evidence arrive, and where is the document?"""
    rows = []
    for q in questions:
        hits = [r.search(q.question) for r in retrievers]
        ranking = rt.rrf([rt.to_doc_ranking(h, cn.DEPTH) for h in hits])
        passages = an.top_chunks_per_doc(hits, ranking[: an.TOP_K], an.CHUNKS_PER_DOC)
        rows.append(
            {
                "id": q.id,
                "arrives": any(cn.has_evidence(q, p.text) for p in passages),
                "reachable": any(cn.has_evidence(q, c.text) for c in chunks),
                "words": sum(len(p.text.split()) for p in passages),
                "mrr": ev.reciprocal_rank(ranking, q.relevant_docs),
                "recall5": ev.recall_at(ranking, q.relevant_docs, 5),
            }
        )
    return rows


def report(rows: dict[str, list[dict]], sizes: dict[str, list[int]], holdout: set[str]) -> str:
    """`rows` and `sizes` (words of each chunk) are keyed by cut: old, new."""
    got = {
        k: {r["id"] for r in rs if r["arrives"] and r["id"] in holdout} for k, rs in rows.items()
    }
    table = [
        ("chunks", lambda k: f"{len(sizes[k])}"),
        ("chunks under 20 words", lambda k: f"{sum(n < 20 for n in sizes[k])}"),
        (f"evidence arrives, of {len(holdout)}", lambda k: f"{len(got[k])}"),
        (
            f"evidence whole in a chunk, of {len(rows['old'])}",
            lambda k: f"{sum(r['reachable'] for r in rows[k])}",
        ),
        (
            "words read per question",
            lambda k: f"{statistics.mean(r['words'] for r in rows[k]):.0f}",
        ),
        ("MRR", lambda k: f"{statistics.mean(r['mrr'] for r in rows[k]):.3f}"),
        ("recall@5", lambda k: f"{statistics.mean(r['recall5'] for r in rows[k]):.3f}"),
    ]
    lines = [f"{'':36}{'old':>8}{'new':>8}"]
    lines += [f"{name:36}{f('old'):>8}{f('new'):>8}" for name, f in table]
    lines += [
        "",
        f"arrives only with the new cut: {' '.join(sorted(got['new'] - got['old'])) or '-'}",
    ]
    lines += [f"arrives only with the old cut:  {' '.join(sorted(got['old'] - got['new'])) or '-'}"]
    diff = len(got["new"]) - len(got["old"])
    then = "worth the paid test" if diff >= 0 else "the old cut stays"
    lines += ["", f"{diff:+} of {len(holdout)}, the rule asks for 0 or more: {then}"]
    return "\n".join(lines)


def answers_report(rows: dict[str, list[dict]]) -> str:
    """Step 2. `rows` are the scored answers of each cut, one per question."""
    ok = {k: {r["id"] for r in rs if r["score"] >= jd.PASS_MARK} for k, rs in rows.items()}
    total = len(rows["old"])
    before = {r["id"]: r["key"] for r in rows["old"]}
    same = sum(before[r["id"]] == r["key"] for r in rows["new"])
    lines = [f"{k}: {len(ok[k])}/{total} pass" for k in CUTS]
    lines += ["", f"same passages with both cuts, so same answer: {same} of {total}"]
    lines += [f"pass only with the new cut: {' '.join(sorted(ok['new'] - ok['old'])) or '-'}"]
    lines += [f"pass only with the old cut:  {' '.join(sorted(ok['old'] - ok['new'])) or '-'}"]
    diff = len(ok["new"]) - len(ok["old"])
    choice = "use the new cut" if diff >= 0 else "the old cut stays"
    lines += ["", f"{diff:+} of {total}, the rule asks for 0 or more: {choice}"]
    return "\n".join(lines)


def run_answers(ollama_url: str, num_ctx: int) -> None:
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set: run lab-openai first")
    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    import openai

    questions = ex7.select(gs.load(), "holdout")
    contexts = {
        name: an.retrieve_contexts(questions, ollama_url=ollama_url, skip_code=skip_code)
        for name, skip_code in CUTS.items()
    }
    print("loading the judge...", file=sys.stderr)
    judge = tq.load_judge(ollama_url, num_ctx)
    answerer = an.Answerer(openai.OpenAI(), cache=rt.DEFAULT_CACHE / "answers.jsonl")
    n = an.CHUNKS_PER_DOC
    rows = {name: cch.run(questions, {n: c}, answerer, judge) for name, c in contexts.items()}
    print(answers_report(rows))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ollama-url", default="http://localhost:11434")
    p.add_argument("--answers", action="store_true", help="step 2, paid: real answers")
    p.add_argument("--num-ctx", type=int, default=8192)
    args = p.parse_args()
    if args.answers:
        run_answers(args.ollama_url, args.num_ctx)
        return

    docs, questions = rt.load_corpus(), gs.load()
    holdout: Sequence[gs.Question] = ex7.select(questions, "holdout")
    embedder = rt.ollama_embedder("bge-m3", args.ollama_url)
    rows, sizes = {}, {}
    for name, skip_code in CUTS.items():
        chunks = rt.chunk_corpus(docs, skip_code=skip_code)
        print(f"{name}: indexing {len(chunks)} chunks...", file=sys.stderr)
        # Same cache as the other scripts: it goes by content, so old vectors stay valid.
        dense = rt.DenseIndex(chunks, embedder, rt.DEFAULT_CACHE / "embeddings-bge-m3.npz")
        rows[name] = measure(questions, chunks, [rt.BM25(chunks), dense])
        sizes[name] = [len(c.text.split()) for c in chunks]

    print(report(rows, sizes, {q.id for q in holdout}))
    ev.RUNS.mkdir(exist_ok=True)
    out = ev.RUNS / f"compare-chunking-{dt.datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"\nPer question: {out.relative_to(rt.REPO_ROOT)}")


if __name__ == "__main__":
    main()
