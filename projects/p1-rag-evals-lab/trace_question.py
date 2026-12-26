"""One question of the RAG, seen from the inside: search, answer and judge in Langfuse.

Sends one trace per question to a Langfuse running on this machine:

    question
      search   BM25 + dense + RRF: the passages found and their documents
      answer   gpt-6-luna: the prompt it read, what it wrote, tokens and cost
      judge    muse-glimmer: the correctness score, also attached to the trace

A trace says where the time and the money go, and at which step a bad answer
went wrong. Two things are left outside it so the times are honest: preparing
the indexes, and loading the local models, which happens once and not in every
question. The answer cache is not used: a cached answer would take 0 seconds.

The judge is not part of what a user waits for. Time to answer is search + answer.

    --dry-run    free and without Langfuse: search only, prints the passages
    --no-judge   search and answer only

Needs LANGFUSE_BASE_URL, LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY, and the
OpenAI key. Run from the repo root:
    uv run --group p1 python projects/p1-rag-evals-lab/trace_question.py --ids q083
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "exercises"))

import answer as an  # noqa: E402
import golden_set as gs  # noqa: E402
import judges as jd  # noqa: E402
import rerank as rr  # noqa: E402
import retrieval as rt  # noqa: E402

DEPTH = 20
KEYS = ("LANGFUSE_BASE_URL", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")


def build_search(emb_model: str, ollama_url: str) -> Callable[[str], list[rr.Candidate]]:
    """The same search as answer.retrieve_contexts, but callable one question at a time."""
    chunks = rt.chunk_corpus(rt.load_corpus())
    bm25 = rt.BM25(chunks)
    dense = rt.DenseIndex(
        chunks,
        rt.ollama_embedder(emb_model, ollama_url),
        rt.DEFAULT_CACHE / f"embeddings-{emb_model}.npz",
        rt.query_prefix(emb_model),
    )

    def search(question: str) -> list[rr.Candidate]:
        hits = [bm25.search(question), dense.search(question)]
        top = rt.rrf([rt.to_doc_ranking(h, DEPTH) for h in hits])[: an.TOP_K]
        return an.top_chunks_per_doc(hits, top, an.CHUNKS_PER_DOC)

    return search


def trace_question(lf, q: gs.Question, search, answerer: an.Answerer, judge=None) -> dict:
    """Runs one question and records it. `lf` is a Langfuse client; returns a summary."""
    seconds, score = {}, None
    with lf.start_as_current_observation(
        name="question", as_type="chain", input=q.question, metadata={"id": q.id, "type": q.type}
    ) as root:
        start = time.perf_counter()
        with lf.start_as_current_observation(
            name="search", as_type="retriever", input=q.question
        ) as span:
            passages = search(q.question)
            span.update(output=[{"doc": p.doc, "text": p.text} for p in passages])
        seconds["search"] = time.perf_counter() - start

        prompt = an.build_prompt(q.question, passages)
        start = time.perf_counter()
        with lf.start_as_current_observation(
            name="answer",
            as_type="generation",
            model=answerer.model,
            input=[
                {"role": "system", "content": an.SYSTEM},
                {"role": "user", "content": prompt},
            ],
        ) as span:
            res = answerer.answer(prompt)
            price_in, price_out = rr.PRICES_USD[answerer.model]
            cost = {
                "input": res["input_tokens"] * price_in / 1e6,
                "output": res["output_tokens"] * price_out / 1e6,
            }
            span.update(
                output=res["answer"],
                usage_details={"input": res["input_tokens"], "output": res["output_tokens"]},
                cost_details=cost,
            )
        seconds["answer"] = time.perf_counter() - start
        root.update(output=res["answer"])

        if judge:
            row = {"question": q.question, "answer": res["answer"], "golden_answer": q.answer}
            start = time.perf_counter()
            with lf.start_as_current_observation(
                name="judge", as_type="evaluator", input=row, metadata={"model": jd.LOCAL}
            ) as span:
                score, reason, _ = judge(row)
                span.update(output={"score": score, "reason": reason})
            seconds["judge"] = time.perf_counter() - start
            root.score_trace(name="correctness", value=score, comment=reason)
        trace_id = root.trace_id
    return {
        "id": q.id,
        "trace_id": trace_id,
        "answer": res["answer"],
        "docs": [p.doc for p in passages],
        "seconds": seconds,
        "cost_usd": sum(cost.values()),
        "score": score,
    }


def report(r: dict) -> str:
    lines = [f"{r['id']}  {r['answer']}", ""]
    lines += [f"  {step:7} {s:6.2f} s" for step, s in r["seconds"].items()]
    lines.append(f"  cost    {r['cost_usd']:.5f} USD")
    if r["score"] is not None:
        verdict = "pass" if r["score"] >= jd.PASS_MARK else "fail"
        lines.append(f"  score   {r['score']:.2f} ({verdict}, pass mark {jd.PASS_MARK})")
    return "\n".join(lines)


def load_judge(ollama_url: str, num_ctx: int):
    """The P1 judge, already in memory so its loading time stays out of the trace."""
    import calibrate_judge as cj
    import ex08_synthetic as ex8

    body = json.dumps({"model": jd.LOCAL, "options": {"num_ctx": num_ctx}}).encode()
    req = urllib.request.Request(
        f"{ollama_url}/api/generate", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        r.read()
    options = argparse.Namespace(
        ollama=jd.LOCAL, ollama_url=ollama_url, num_ctx=num_ctx, think=jd.LOCAL_THINK, model=None
    )
    return cj.geval_measure(ex8.synth_model(options)[1])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ids", default="q083", help="comma-separated question ids")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-judge", action="store_true")
    p.add_argument("--ollama-url", default="http://localhost:11434")
    p.add_argument("--num-ctx", type=int, default=8192)
    args = p.parse_args()

    questions = an.pick(gs.load(), args.ids.split(","))
    if not questions:
        raise SystemExit(f"no question with id {args.ids}")
    if not args.dry_run:
        missing = [k for k in (*KEYS, "OPENAI_API_KEY") if not os.environ.get(k)]
        if missing:
            raise SystemExit(f"not set: {', '.join(missing)}")

    print("preparing the search...", file=sys.stderr)
    search = build_search("bge-m3", args.ollama_url)
    search("warm up")  # loads the embedding model
    if args.dry_run:
        for q in questions:
            print(f"\n{q.id}  {q.question}")
            for passage in search(q.question):
                print(f"  {passage.doc}")
        print("\nDry run: nothing sent to Langfuse, no answer written.")
        return

    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    import openai
    from langfuse import Langfuse

    lf = Langfuse()
    if not lf.auth_check():
        raise SystemExit("Langfuse is not reachable or rejects the keys: is it running?")
    judge = None
    if not args.no_judge:
        print("loading the judge...", file=sys.stderr)
        judge = load_judge(args.ollama_url, args.num_ctx)
    answerer = an.Answerer(openai.OpenAI())
    for q in questions:
        r = trace_question(lf, q, search, answerer, judge)
        print(f"\n{report(r)}\n  trace   {lf.get_trace_url(trace_id=r['trace_id'])}")
    lf.flush()


if __name__ == "__main__":
    main()
