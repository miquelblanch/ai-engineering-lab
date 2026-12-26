"""3 against 5 chunks per document, with real answers: step 2 of chunks_needed.py.

gpt-6-luna answers the 80 holdout questions with each setting and the P1 judge
(muse-glimmer, `--think low`, pass mark 0.9) scores every answer against the golden
one. The rule was fixed before measuring: 5 replaces 3 only if at least
MIN_GAIN more answers pass, net of any lost.

Answers are cached and scores saved one by one, so an interrupted run goes on where
it stopped. The same question can also pass or fail by chance between two runs;
the report lists the questions that change, to read them in Langfuse.

    --dry-run   free: words to read and estimated cost, no answers and no judge

    uv run --group p1 python projects/p1-rag-evals-lab/compare_chunks.py --dry-run
    uv run --group p1 python projects/p1-rag-evals-lab/compare_chunks.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "exercises"))

import answer as an  # noqa: E402
import chunks_needed as cn  # noqa: E402
import ex07_dataset as ex7  # noqa: E402
import golden_set as gs  # noqa: E402
import judges as jd  # noqa: E402
import rerank as rr  # noqa: E402
import retrieval as rt  # noqa: E402
import trace_question as tq  # noqa: E402

SETTINGS = (an.CHUNKS_PER_DOC, cn.CANDIDATE)
SCORES = an.RUNS / "compare-chunks-scores.jsonl"
TOKENS_PER_WORD, OUTPUT_TOKENS = 2.5, 100  # rough, only for the estimate


def load_scores(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return {r["key"]: r for r in rows}


def run(questions, contexts, answerer: an.Answerer, judge, path: Path = SCORES) -> list[dict]:
    """One row per question and setting. `contexts[n][id]` are the passages for n chunks."""
    saved, rows = load_scores(path), []
    price_in, price_out = rr.PRICES_USD[answerer.model]
    total = len(questions) * len(contexts)
    for q in questions:
        for n, passages in contexts.items():
            res = answerer.answer(an.build_prompt(q.question, passages[q.id]))
            key = f"{q.id}|{n}|{res['key']}"
            if key not in saved:
                row = {"question": q.question, "answer": res["answer"], "golden_answer": q.answer}
                start = time.perf_counter()
                score, reason, _ = judge(row)
                saved[key] = {
                    "key": key,
                    "id": q.id,
                    "chunks": n,
                    **row,
                    "score": score,
                    "reason": reason,
                    "seconds": round(time.perf_counter() - start, 2),
                    "answer_seconds": res["latency_s"],
                    "cost_usd": (res["input_tokens"] * price_in + res["output_tokens"] * price_out)
                    / 1e6,
                }
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(saved[key]) + "\n")
            rows.append(saved[key])
            print(f"\r{len(rows)}/{total}", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    return rows


def report(rows: Sequence[dict]) -> str:
    old, new = SETTINGS
    passed = {
        n: {r["id"] for r in rows if r["chunks"] == n and r["score"] >= jd.PASS_MARK}
        for n in SETTINGS
    }
    total = len({r["id"] for r in rows})
    lines = ["chunks  pass    USD per 1,000 answers"]
    for n in SETTINGS:
        costs = [r["cost_usd"] for r in rows if r["chunks"] == n]
        lines.append(f"{n:6}  {len(passed[n])}/{total}   {1000 * sum(costs) / len(costs):.2f}")
    won, lost = sorted(passed[new] - passed[old]), sorted(passed[old] - passed[new])
    lines += ["", f"pass only with {new}: {' '.join(won) or '-'}"]
    lines += [f"pass only with {old}: {' '.join(lost) or '-'}"]
    gain = len(won) - len(lost)
    choice = new if gain >= cn.MIN_GAIN else old
    lines += ["", f"net gain {gain:+}, the rule asks for {cn.MIN_GAIN}: use {choice} chunks"]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--ollama-url", default="http://localhost:11434")
    p.add_argument("--num-ctx", type=int, default=8192)
    args = p.parse_args()

    if not args.dry_run and not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set: run lab-openai first")
    questions = ex7.select(gs.load(), "holdout")
    contexts = {
        n: an.retrieve_contexts(questions, ollama_url=args.ollama_url, chunks_per_doc=n)
        for n in SETTINGS
    }
    if args.dry_run:
        price_in, price_out = rr.PRICES_USD[an.DEFAULT_MODEL]
        usd = 0.0
        for n in SETTINGS:
            words = sum(len(p.text.split()) for q in questions for p in contexts[n][q.id])
            usd += (words * TOKENS_PER_WORD * price_in) / 1e6
            usd += len(questions) * OUTPUT_TOKENS * price_out / 1e6
            print(f"{n} chunks: {words / len(questions):.0f} words per question")
        print(f"{len(questions) * len(SETTINGS)} answers, about {usd:.2f} USD. Nothing was run.")
        return

    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    import openai

    print("loading the judge...", file=sys.stderr)
    judge = tq.load_judge(args.ollama_url, args.num_ctx)
    answerer = an.Answerer(openai.OpenAI(), cache=rt.DEFAULT_CACHE / "answers.jsonl")
    print(report(run(questions, contexts, answerer, judge)))


if __name__ == "__main__":
    main()
