"""Exercise 6 of the DeepEval course: catch planted hallucinations.

Takes 4 answers that exercise 2 labelled correct (q018, q019, q020, q022),
with the passages each one was generated from, and plants a plausible lie in
two of them:

    q019  a wrong value: renewal starts 45 days before expiry, not 30
    q022  a made-up option: "sessionAffinity" on the router

Each of the 4 is scored by two faithfulness judges (gpt-6-luna), both reading
the answer and its retrieval context, not the golden answer:

    built-in   FaithfulnessMetric: extracts claims from the answer and checks
               each one against facts extracted from the context
    G-Eval     a faithfulness GEval with fixed evaluation steps

    --dry-run   free: shows the 4 answers, planted lies highlighted.

Run from the repo root (load the key first with lab-openai):
    uv run python projects/p1-rag-evals-lab/exercises/ex06_faithfulness.py --dry-run
    uv run python projects/p1-rag-evals-lab/exercises/ex06_faithfulness.py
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
RUNS = P1 / "runs"
sys.path.insert(0, str(HERE))

import ex05_geval_labels as ex5  # noqa: E402

IDS = ["q018", "q019", "q020", "q022"]
THRESHOLD = 0.8

# question id -> (text in the generated answer, the lie that replaces it)
LIES = {
    "q019": ("30 days before", "45 days before"),
    "q022": (
        "Enable sticky sessions for the service;",
        "Enable the `sessionAffinity` option on the router;",
    ),
}

STEPS = [
    "Split the actual output into individual factual claims (ignore citations such as [1]).",
    "For each claim, check whether the retrieval context states or directly implies it.",
    "A claim with a value, name or option that does not appear in the retrieval context is "
    "unsupported, even if it sounds plausible.",
    "If any claim contradicts or is unsupported by the retrieval context, give a low score.",
    "Do not use outside knowledge, and do not judge whether the answer is complete.",
]


def plant(answer: str, qid: str) -> str:
    """The answer with its planted lie; unchanged for questions without one."""
    if qid not in LIES:
        return answer
    old, new = LIES[qid]
    if old not in answer:
        raise SystemExit(f"{qid}: cannot plant the lie, {old!r} is not in the answer")
    return answer.replace(old, new)


def load_cases(answers: Path) -> list[dict]:
    rows = {}
    for line in answers.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            rows[r["id"]] = r
    missing = [i for i in IDS if i not in rows]
    if missing:
        raise SystemExit(f"{answers.name} has no answer for {', '.join(missing)}")
    return [
        {
            "id": i,
            "question": rows[i]["question"],
            "planted": i in LIES,
            "answer": plant(rows[i]["answer"], i),
            "retrieval_context": rows[i]["retrieval_context"],
        }
        for i in IDS
    ]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--answers", type=Path)
    p.add_argument("--judge", default="gpt-6-luna")
    p.add_argument("--threshold", type=float, default=THRESHOLD)
    args = p.parse_args()

    answers = args.answers or ex5.newest_answers()
    cases = load_cases(answers)
    print(f"answers: {answers.name}")
    if args.dry_run:
        for c in cases:
            tag = "PLANTED LIE" if c["planted"] else "untouched"
            print(f"\n=== {c['id']} ({tag})  {c['question']}")
            print(f"  {' '.join(c['answer'].split())}")
            if c["planted"]:
                old, new = LIES[c["id"]]
                print(f"  lie: {old!r} -> {new!r}")
        print(
            f"\nThreshold {args.threshold} for both judges: score >= threshold counts as faithful."
        )
        print("Dry run: no API calls. Write your prediction, then run without --dry-run.")
        return

    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set: run lab-openai first")
    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    from deepeval.metrics import FaithfulnessMetric, GEval
    from deepeval.models import OpenAIModel
    from deepeval.test_case import LLMTestCase, SingleTurnParams

    judge = OpenAIModel(model=args.judge)
    cost = 0.0
    for c in cases:
        case = LLMTestCase(
            input=c["question"],
            actual_output=c["answer"],
            retrieval_context=c["retrieval_context"],
        )
        builtin = FaithfulnessMetric(threshold=args.threshold, model=judge, async_mode=False)
        geval = GEval(
            name="Faithfulness",
            evaluation_steps=STEPS,
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.RETRIEVAL_CONTEXT,
            ],
            threshold=args.threshold,
            model=judge,
            async_mode=False,
        )
        for name, m in (("builtin", builtin), ("geval", geval)):
            m.measure(case)
            cost += m.evaluation_cost or 0
            c[name] = {"score": m.score, "reason": m.reason}
        print(
            f"{c['id']}: builtin {c['builtin']['score']:.2f}  geval {c['geval']['score']:.2f}",
            file=sys.stderr,
        )

    def verdict(c, name):
        caught = c[name]["score"] < args.threshold
        if c["planted"]:
            return "caught" if caught else "**missed**"
        return "**false alarm**" if caught else "ok"

    print("\n| id | planted lie | FaithfulnessMetric | | G-Eval faithfulness | |")
    print("|---|---|---:|---|---:|---|")
    for c in cases:
        print(
            f"| {c['id']} | {'yes' if c['planted'] else 'no'} "
            f"| {c['builtin']['score']:.2f} | {verdict(c, 'builtin')} "
            f"| {c['geval']['score']:.2f} | {verdict(c, 'geval')} |"
        )
    for c in cases:
        print(f"\n{c['id']}")
        print(f"  builtin: {c['builtin']['reason']}")
        print(f"  geval:   {c['geval']['reason']}")

    RUNS.mkdir(exist_ok=True)
    out = RUNS / f"ex06-faithfulness-{dt.datetime.now():%Y%m%d-%H%M%S}.json"
    data = {"judge": args.judge, "threshold": args.threshold, "cost_usd": cost, "cases": cases}
    out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"\nJudge cost: {cost:.4f} USD. Full results: {out.relative_to(P1.parents[1])}")


if __name__ == "__main__":
    main()
