"""Exercise 5 of the DeepEval course: a correctness judge, calibrated by hand.

Takes the 10 answers that answer.py generated in exercise 2 and my 10 hand
labels (ex02_labels.json), scores each answer with a G-Eval "Correctness"
metric (actual_output vs the golden answer) and counts how often the judge's
pass/fail agrees with my ok/wrong.

Unlike exercise 5a, the metric gets fixed evaluation_steps instead of a
criteria sentence, so every run uses the same steps and DeepEval does not
spend a call generating them.

    --dry-run   free: shows each answer next to its golden answer and my label.
                Use it to write the prediction first (how many of 10 agree).
    --answers   the answers JSONL to judge (default: the newest runs/answers-*.jsonl).
    --ollama    use a local Ollama model as the judge instead of gpt-6-luna.

Run from the repo root (load the key first with lab-openai):
    uv run python projects/p1-rag-evals-lab/exercises/ex05_geval_labels.py --dry-run
    uv run python projects/p1-rag-evals-lab/exercises/ex05_geval_labels.py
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
LABELS = HERE / "ex02_labels.json"

THRESHOLD = 0.8

STEPS = [
    "Compare every fact in the actual output with the expected output.",
    "If the actual output contradicts any fact in the expected output, give a very low score.",
    "Lower the score for each fact of the expected output that the actual output leaves out.",
    "If the actual output says it does not know, give a very low score.",
    "Extra details that do not contradict the expected output are acceptable.",
    "Ignore wording, citations such as [1], and formatting.",
]


def newest_answers(runs: Path = RUNS) -> Path:
    files = sorted(runs.glob("answers-*.jsonl"))
    if not files:
        raise SystemExit(f"no answers-*.jsonl in {runs}: run answer.py first")
    return files[-1]


def load_rows(answers: Path, labels: Path = LABELS) -> list[dict]:
    """The answered questions that have a hand label, with the label attached."""
    mine = json.loads(labels.read_text(encoding="utf-8"))["labels"]
    rows = []
    for line in answers.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r["id"] in mine:
                rows.append({**r, "my_label": mine[r["id"]]})
    missing = sorted(set(mine) - {r["id"] for r in rows})
    if missing:
        print(f"warning: no answer for {', '.join(missing)}", file=sys.stderr)
    return rows


def agreement(rows: list[dict]) -> tuple[int, list[dict]]:
    """How many judge verdicts match my label, and the rows where they don't."""
    disagree = [r for r in rows if (r["my_label"] == "ok") != r["judge_pass"]]
    return len(rows) - len(disagree), disagree


def table(rows: list[dict]) -> str:
    lines = [
        "| id | my label | judge score | judge | agree |",
        "|---|---|---:|---|---|",
    ]
    for r in rows:
        judge = "ok" if r["judge_pass"] else "wrong"
        agree = "yes" if judge == r["my_label"] else "**no**"
        lines.append(f"| {r['id']} | {r['my_label']} | {r['score']:.2f} | {judge} | {agree} |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--answers", type=Path)
    p.add_argument("--judge", default="gpt-6-luna")
    p.add_argument("--ollama", help="local judge model, e.g. qwen3:32b")
    p.add_argument("--ollama-url", default="http://localhost:11434")
    p.add_argument("--threshold", type=float, default=THRESHOLD)
    args = p.parse_args()

    answers = args.answers or newest_answers()
    rows = load_rows(answers)
    print(f"answers: {answers.name}  ({len(rows)} labelled)")
    if args.dry_run:
        for r in rows:
            print(f"\n=== {r['id']}  my label: {r['my_label']}")
            print(f"Q: {r['question']}")
            print(f"Golden:    {r['golden_answer']}")
            print(f"Generated: {' '.join(r['answer'].split())}")
        print("\nEvaluation steps:")
        for i, s in enumerate(STEPS, 1):
            print(f"  {i}. {s}")
        print(f"Threshold {args.threshold}: score >= threshold counts as ok.")
        print("Dry run: no API calls. Write your prediction, then run without --dry-run.")
        return

    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    from deepeval.metrics import GEval
    from deepeval.test_case import LLMTestCase, SingleTurnParams

    if args.ollama:
        from deepeval.models import OllamaModel

        judge, judge_name = OllamaModel(model=args.ollama, base_url=args.ollama_url), args.ollama
    else:
        if not os.environ.get("OPENAI_API_KEY"):
            raise SystemExit("OPENAI_API_KEY is not set: run lab-openai first")
        from deepeval.models import OpenAIModel

        judge, judge_name = OpenAIModel(model=args.judge), args.judge

    cost = 0.0
    for r in rows:
        metric = GEval(
            name="Correctness",
            evaluation_steps=STEPS,
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
            ],
            threshold=args.threshold,
            model=judge,
            async_mode=False,
        )
        metric.measure(
            LLMTestCase(
                input=r["question"], actual_output=r["answer"], expected_output=r["golden_answer"]
            )
        )
        r["score"], r["reason"] = metric.score, metric.reason
        r["judge_pass"] = metric.score >= args.threshold
        cost += metric.evaluation_cost or 0
        print(f"{r['id']}: {metric.score:.2f}", file=sys.stderr)

    agreed, disagree = agreement(rows)
    print("\n" + table(rows))
    print(f"\nAgreement: {agreed}/{len(rows)}")
    for r in disagree:
        print(f"\n{r['id']} (you: {r['my_label']}, judge: {r['score']:.2f})\n  {r['reason']}")

    RUNS.mkdir(exist_ok=True)
    out = RUNS / f"ex05-geval-labels-{dt.datetime.now():%Y%m%d-%H%M%S}.json"
    keep = ["id", "my_label", "score", "judge_pass", "reason", "answer", "golden_answer"]
    data = {
        "judge": judge_name,
        "threshold": args.threshold,
        "answers": answers.name,
        "agreement": f"{agreed}/{len(rows)}",
        "cost_usd": cost,
        "rows": [{k: r[k] for k in keep} for r in rows],
    }
    out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"\nJudge cost: {cost:.4f} USD. Full results: {out.relative_to(P1.parents[1])}")


if __name__ == "__main__":
    main()
