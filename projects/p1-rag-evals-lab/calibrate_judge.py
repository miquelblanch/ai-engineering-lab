"""Can I trust the judge? Its verdicts against my 20 blind labels.

Takes the answers and labels from label_answers.py, scores each answer with the
G-Eval "Correctness" metric of exercise 5 (same steps, same 0.8 threshold, both
fixed before these labels existed) and compares verdicts.

It reports three things:

    agreement   how many verdicts match my labels
    kappa       the agreement left after removing what chance would give:
                0 = no better than chance, 1 = always agrees with me
    mistakes    too soft (passes an answer I marked wrong) or
                too harsh (fails an answer I marked ok)

Answers I labelled "unsure" are left out and counted apart. They are likely the
harder ones, so the agreement speaks only for answers I could judge.

    --labels FILE    which labels to compare with (default: the first round).
    --dry-run        free: checks that answers and labels match, no judge calls.
    --ollama MODEL   a local judge instead of gpt-6-luna (--think as in ex08).

Every score is saved as it arrives: run the same command again to resume.
20 answers give a rough estimate: one verdict more or less moves kappa by
about 0.1.

Run from the repo root (load the key first with lab-openai):
    uv run python projects/p1-rag-evals-lab/calibrate_judge.py --dry-run
    uv run python projects/p1-rag-evals-lab/calibrate_judge.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "exercises"))

import answer as an  # noqa: E402
import ex05_geval_labels as ex5  # noqa: E402
import ex08_synthetic as ex8  # noqa: E402
import label_answers as la  # noqa: E402

LABELS = HERE / "judge_labels.json"


def load_rows(answers: Path = la.ANSWERS, labels: Path = LABELS) -> list[dict]:
    """The answers with my label attached; stops if the two files don't match."""
    if not answers.is_file():
        raise SystemExit(f"no {answers.name}: run label_answers.py first, on the same machine")
    mine = json.loads(labels.read_text(encoding="utf-8"))["labels"]
    rows = [json.loads(x) for x in answers.read_text(encoding="utf-8").splitlines() if x]
    if {r["id"] for r in rows} != set(mine):
        raise SystemExit(f"{answers.name} and {labels.name} hold different questions")
    return [{**r, "my_label": mine[r["id"]]["label"]} for r in rows]


def split_unsure(rows: list[dict]) -> tuple[list[dict], list[str]]:
    """The rows with a clear label, and the ids of those I could not judge."""
    clear = [r for r in rows if r["my_label"] != "unsure"]
    if not clear:
        raise SystemExit("every label is unsure: nothing to compare")
    return clear, sorted(r["id"] for r in rows if r["my_label"] == "unsure")


def kappa(rows: list[dict]) -> float | None:
    """Cohen's kappa for two verdicts. None when chance alone explains everything."""
    n = len(rows)
    mine = sum(r["my_label"] == "ok" for r in rows) / n
    judge = sum(r["judge_pass"] for r in rows) / n
    observed = ex5.agreement(rows)[0] / n
    chance = mine * judge + (1 - mine) * (1 - judge)
    return None if chance == 1 else (observed - chance) / (1 - chance)


def report(rows: list[dict]) -> str:
    agreed, disagree = ex5.agreement(rows)
    k = kappa(rows)
    soft = [r["id"] for r in disagree if r["judge_pass"]]
    harsh = [r["id"] for r in disagree if not r["judge_pass"]]
    lines = [
        ex5.table(rows),
        "",
        f"Agreement: {agreed}/{len(rows)}",
        f"Kappa:     {'undefined' if k is None else f'{k:.2f}'}",
        f"Too soft:  {len(soft)}  {' '.join(soft)}".rstrip(),
        f"Too harsh: {len(harsh)}  {' '.join(harsh)}".rstrip(),
    ]
    for r in disagree:
        lines += [
            f"\n{r['id']}  you: {r['my_label']}, judge: {r['score']:.2f}",
            f"  Reference: {r['golden_answer']}",
            f"  Answer:    {' '.join(r['answer'].split())}",
            f"  Judge:     {r['reason']}",
        ]
    return "\n".join(lines)


def judge_rows(rows: list[dict], measure, path: Path) -> list[dict]:
    """Score every row, reusing those already in `path`.

    `measure(row)` returns (score, reason, cost in USD or None).
    """
    saved = {}
    if path.is_file():
        for x in path.read_text(encoding="utf-8").splitlines():
            if x:
                s = json.loads(x)
                saved[s["id"], s["answer"]] = s
    out = []
    for i, r in enumerate(rows, 1):
        s = saved.get((r["id"], r["answer"]))
        if s is None:
            start = time.perf_counter()
            score, reason, cost = measure(r)
            s = {
                "id": r["id"],
                "answer": r["answer"],
                "score": score,
                "reason": reason,
                "cost_usd": cost,
                "seconds": round(time.perf_counter() - start, 2),
            }
            path.parent.mkdir(exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(s) + "\n")
        out.append({**r, **s, "judge_pass": s["score"] >= ex5.THRESHOLD})
        print(f"{i}/{len(rows)} judged", file=sys.stderr)
    return out


def geval_measure(model):
    from deepeval.metrics import GEval
    from deepeval.test_case import LLMTestCase, SingleTurnParams

    def measure(r: dict):
        metric = GEval(
            name="Correctness",
            evaluation_steps=ex5.STEPS,
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
            ],
            threshold=ex5.THRESHOLD,
            model=model,
            async_mode=False,
        )
        metric.measure(
            LLMTestCase(
                input=r["question"], actual_output=r["answer"], expected_output=r["golden_answer"]
            ),
            _show_indicator=False,
        )
        return metric.score, metric.reason, metric.evaluation_cost

    return measure


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--labels", type=Path, default=LABELS)
    p.add_argument("--model", default="gpt-6-luna")
    p.add_argument("--ollama", help="local judge, e.g. muse-glimmer-1.5:30b")
    p.add_argument("--ollama-url", default="http://localhost:11434")
    p.add_argument("--num-ctx", type=int, default=8192)
    p.add_argument("--think", help="Ollama reasoning: true, false, or low/medium/high")
    args = p.parse_args()

    every = load_rows(labels=args.labels)
    rows, unsure = split_unsure(every)
    ok = sum(r["my_label"] == "ok" for r in rows)
    print(f"{len(rows)} answers: you marked {ok} ok and {len(rows) - ok} wrong.")
    if unsure:
        print(f"Left out, you were not sure: {len(unsure)} of {len(every)}  {' '.join(unsure)}")
    if args.dry_run:
        print("Dry run: no judge calls.")
        return
    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    name, model, _ = ex8.synth_model(args)
    path = an.RUNS / f"judge-scores-{ex8.slug(name)}.jsonl"
    scored = judge_rows(rows, geval_measure(model), path)
    print(f"\nJudge: {name}\n\n{report(scored)}")
    print(f"\nCost: {sum(r['cost_usd'] or 0 for r in scored):.4f} USD")


if __name__ == "__main__":
    main()
