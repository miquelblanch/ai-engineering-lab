"""Exercise 7 of the DeepEval course: the golden set as a DeepEval dataset.

Stops building test cases one by one. 20 questions from golden/public.jsonl
(the first 10 identifier and the first 10 semantic) become `Golden`s in an
`EvaluationDataset`. answer.py answers each one (RRF top 5 + gpt-6-luna,
cached), and a single `evaluate()` call scores all 20 with three metrics:

    answer relevancy    does the answer address the question?
    faithfulness        is every claim backed by the retrieved passages?
                        (G-Eval version from exercise 6 by default, because the
                        built-in one let an invented option through)
    contextual recall   does the context hold everything in the golden answer?

It prints the mean of each metric by question type and the three worst
questions, and writes everything to runs/ex07-dataset-*.json.

Why evaluate() and not evals_iterator(): in DeepEval 4.3 evals_iterator runs
metrics on traces (@observe spans), which is exercise 9. Here every test case
is complete before scoring, so evaluate() is the direct tool.

    --dry-run   free: lists the 20 questions and their RRF top 5, no API calls.
    --faithfulness builtin   use FaithfulnessMetric instead of the G-Eval one.
    --chunks-per-doc 3       pass the 3 best chunks of each of the 5 documents
                             instead of 1 (up to 15 passages). The answer cache
                             is keyed by the prompt, so the two modes never mix.
    --compare FILE           print the per-question change against an earlier
                             ex07 run (e.g. the 1-chunk baseline).

Run from the repo root (load the key first with lab-openai):
    uv run python projects/p1-rag-evals-lab/exercises/ex07_dataset.py --dry-run
    uv run python projects/p1-rag-evals-lab/exercises/ex07_dataset.py
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
P1 = HERE.parent
RUNS = P1 / "runs"
sys.path.insert(0, str(P1))
sys.path.insert(0, str(HERE))

import answer as an  # noqa: E402
import ex06_faithfulness as ex6  # noqa: E402
import golden_set as gs  # noqa: E402
import retrieval as rt  # noqa: E402

PER_TYPE = 10
METRICS = ["Answer Relevancy", "Faithfulness", "Contextual Recall"]


def pick(questions, per_type: int = PER_TYPE):
    """The first `per_type` identifier and semantic questions, in id order."""
    out = []
    for qtype in ("identifier", "semantic"):
        out += [q for q in questions if q.type == qtype][:per_type]
    return sorted(out, key=lambda q: q.id)


def to_goldens(questions):
    from deepeval.dataset import Golden

    return [
        Golden(
            input=q.question,
            expected_output=q.answer,
            name=q.id,
            additional_metadata={"id": q.id, "type": q.type},
        )
        for q in questions
    ]


def rows_from(result, types: dict[str, str]) -> list[dict]:
    """One row per test case: id, type, a score per metric and its reason."""
    rows = []
    for tr in result.test_results:
        row = {"id": tr.name, "type": types.get(tr.name, "?"), "scores": {}, "reasons": {}}
        for md in tr.metrics_data or []:
            name = "Faithfulness" if md.name.startswith("Faithfulness") else md.name
            row["scores"][name] = md.score
            row["reasons"][name] = md.reason or md.error
        rows.append(row)
    return sorted(rows, key=lambda r: r["id"])


def mean_score(row: dict) -> float:
    vals = [v for v in row["scores"].values() if v is not None]
    return sum(vals) / len(vals) if vals else 0.0


def summary(rows: list[dict]) -> dict[str, dict[str, float]]:
    """Mean of each metric by question type, plus 'all'."""
    out = {}
    for group in ("identifier", "semantic", "all"):
        sel = [r for r in rows if group == "all" or r["type"] == group]
        out[group] = {
            m: statistics.mean(r["scores"][m] for r in sel if r["scores"].get(m) is not None)
            for m in METRICS
            if any(r["scores"].get(m) is not None for r in sel)
        }
    return out


def worst(rows: list[dict], n: int = 3) -> list[dict]:
    return sorted(rows, key=lambda r: (mean_score(r), r["id"]))[:n]


def squash(text: str) -> str:
    return " ".join(text.split()).lower()


def compare(rows: list[dict], before: dict) -> list[str]:
    """Lines with the change in mean score per question against an earlier run."""
    old = {r["id"]: r for r in before["rows"]}
    lines = ["| id | before | after | change |", "|---|---:|---:|---:|"]
    for r in sorted(rows, key=lambda r: r["id"]):
        if r["id"] in old:
            a, b = mean_score(old[r["id"]]), mean_score(r)
            mark = "" if abs(b - a) < 0.005 else (" up" if b > a else " **down**")
            lines.append(f"| {r['id']} | {a:.2f} | {b:.2f} | {b - a:+.2f}{mark} |")
    return lines


def passed(rows: list[dict]) -> str:
    """Test cases where every metric reaches DeepEval's default threshold, 0.5."""
    ok = sum(1 for r in rows if all((v or 0) >= 0.5 for v in r["scores"].values()))
    return f"{ok}/{len(rows)}"


def fmt(v) -> str:
    return "-" if v is None else f"{v:.2f}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--judge", default="gpt-6-luna")
    p.add_argument("--faithfulness", default="geval", choices=["geval", "builtin"])
    p.add_argument("--eur-per-usd", type=float, default=0.86)
    p.add_argument("--chunks-per-doc", type=int, default=1)
    p.add_argument("--compare", type=Path, help="earlier runs/ex07-dataset-*.json to diff against")
    args = p.parse_args()

    questions = pick(gs.load())
    types = {q.id: q.type for q in questions}
    contexts = an.retrieve_contexts(questions, chunks_per_doc=args.chunks_per_doc)
    if args.dry_run:
        for q in questions:
            ev = squash(q.evidence)
            passages = contexts[q.id]
            hit = any(ev and ev in squash(c.text) for c in passages)
            print(f"\n=== {q.id} ({q.type}) {q.question}")
            print(f"  {len(passages)} passages; golden evidence in them: {'yes' if hit else 'no'}")
            for i, c in enumerate(passages, 1):
                print(f"  {'*' if c.doc in q.relevant_docs else ' '}{i}. {c.doc}")
        print("\n* = document the golden set marks as relevant.")
        print("Dry run: no API calls. Write your prediction, then run without --dry-run.")
        return

    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set: run lab-openai first")
    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    import openai
    from deepeval import evaluate
    from deepeval.dataset import EvaluationDataset
    from deepeval.evaluate.configs import DisplayConfig
    from deepeval.metrics import (
        AnswerRelevancyMetric,
        ContextualRecallMetric,
        FaithfulnessMetric,
        GEval,
    )
    from deepeval.models import OpenAIModel
    from deepeval.test_case import LLMTestCase, SingleTurnParams

    dataset = EvaluationDataset(goldens=to_goldens(questions))
    answerer = an.Answerer(openai.OpenAI(), cache=rt.DEFAULT_CACHE / "answers.jsonl")
    price_in, price_out = an.rr.PRICES_USD[answerer.model]
    gen_eur = 0.0
    for golden in dataset.goldens:
        passages = contexts[golden.name]
        res = answerer.answer(an.build_prompt(golden.input, passages))
        if not res["cached"]:
            cost = res["input_tokens"] * price_in + res["output_tokens"] * price_out
            gen_eur += cost / 1e6 * args.eur_per_usd
        dataset.add_test_case(
            LLMTestCase(
                name=golden.name,
                input=golden.input,
                actual_output=res["answer"],
                expected_output=golden.expected_output,
                retrieval_context=[c.text for c in passages],
            )
        )
        print(f"{golden.name}: {res['answer'][:90]}", file=sys.stderr)

    judge = OpenAIModel(model=args.judge)
    if args.faithfulness == "builtin":
        faith = FaithfulnessMetric(model=judge)
    else:
        faith = GEval(
            name="Faithfulness",
            evaluation_steps=ex6.STEPS,
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.RETRIEVAL_CONTEXT,
            ],
            model=judge,
        )
    metrics = [AnswerRelevancyMetric(model=judge), faith, ContextualRecallMetric(model=judge)]
    result = evaluate(
        test_cases=dataset.test_cases,
        metrics=metrics,
        display_config=DisplayConfig(print_results=False, show_indicator=True),
    )
    rows = rows_from(result, types)
    summ = summary(rows)

    print("\n| type | " + " | ".join(METRICS) + " |")
    print("|---|" + "---:|" * len(METRICS))
    for group, means in summ.items():
        print(f"| {group} | " + " | ".join(fmt(means.get(m)) for m in METRICS) + " |")

    print("\n| id | type | " + " | ".join(METRICS) + " | mean |")
    print("|---|---|" + "---:|" * (len(METRICS) + 1))
    for r in sorted(rows, key=mean_score):
        cells = " | ".join(fmt(r["scores"].get(m)) for m in METRICS)
        print(f"| {r['id']} | {r['type']} | {cells} | {mean_score(r):.2f} |")

    print("\nThe three worst:")
    for r in worst(rows):
        print(f"\n{r['id']} ({r['type']})  mean {mean_score(r):.2f}")
        for m in METRICS:
            if (r["scores"].get(m) or 0) < 1:
                print(f"  {m} {fmt(r['scores'].get(m))}: {r['reasons'].get(m)}")

    RUNS.mkdir(exist_ok=True)
    if args.compare:
        before = json.loads(args.compare.read_text(encoding="utf-8"))
        print(f"\nAgainst {args.compare.name} (chunks per doc {before.get('chunks_per_doc', 1)}):")
        print("\n".join(compare(rows, before)))
        print("\n| all questions | before | after |\n|---|---:|---:|")
        for m in METRICS:
            print(f"| {m} | {fmt(before['summary']['all'].get(m))} | {fmt(summ['all'].get(m))} |")
        print(f"| passed (all metrics >= 0.5) | {passed(before['rows'])} | {passed(rows)} |")

    out = RUNS / f"ex07-dataset-c{args.chunks_per_doc}-{dt.datetime.now():%Y%m%d-%H%M%S}.json"
    data = {
        "judge": args.judge,
        "chunks_per_doc": args.chunks_per_doc,
        "faithfulness": args.faithfulness,
        "generation_eur": gen_eur,
        "summary": summ,
        "rows": rows,
    }
    out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"\nGeneration cost this run: {gen_eur:.4f} EUR (cached answers are free).")
    print(f"Full results: {out.relative_to(P1.parents[1])}")


if __name__ == "__main__":
    main()
