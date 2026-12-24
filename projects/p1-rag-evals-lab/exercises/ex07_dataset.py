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
    --chunks-per-doc 1       pass 1 chunk per document instead of the default 3
                             (answer.CHUNKS_PER_DOC, up to 15 passages): the
                             baseline of runs 1 and 3. The answer cache is keyed
                             by the prompt, so the two modes never mix.
    --compare FILE           print the change against an earlier ex07 run on the
                             same questions (e.g. the 1-chunk baseline).
    --batch 10 --concurrency 4
                             score the test cases in batches, saving each batch
                             to runs/ex07-partial-*.jsonl. A network error retries
                             the batch; if it still fails, run the same command
                             again and it resumes where it stopped.
    --set holdout            the 80 golden questions the default 20 ("dev") leave
                             out, to check a change on questions that did not
                             shape it. Means are also given by corpus.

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
import time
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


def select(questions, which: str):
    """'dev': the 20 questions of `pick`; 'holdout': every other question."""
    dev = pick(questions)
    if which == "dev":
        return dev
    ids = {q.id for q in dev}
    return [q for q in questions if q.id not in ids]


def partial_path(which: str, chunks: int, faithfulness: str) -> Path:
    return RUNS / f"ex07-partial-{which}-c{chunks}-{faithfulness}.jsonl"


def load_partial(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def batches(items: list, size: int) -> list[list]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def rows_from(result, types: dict[str, str], sources: dict[str, str] | None = None) -> list[dict]:
    """One row per test case: id, type, corpus, a score per metric and its reason."""
    sources = sources or {}
    rows = []
    for tr in result.test_results:
        row = {
            "id": tr.name,
            "type": types.get(tr.name, "?"),
            "source": sources.get(tr.name, "?"),
            "scores": {},
            "reasons": {},
        }
        for md in tr.metrics_data or []:
            name = "Faithfulness" if md.name.startswith("Faithfulness") else md.name
            row["scores"][name] = md.score
            row["reasons"][name] = md.reason or md.error
        rows.append(row)
    return sorted(rows, key=lambda r: r["id"])


def mean_score(row: dict) -> float:
    vals = [v for v in row["scores"].values() if v is not None]
    return sum(vals) / len(vals) if vals else 0.0


def groups(rows: list[dict]) -> list[str]:
    """Question types, then the corpora present, then 'all'."""
    srcs = sorted({r.get("source") for r in rows} - {None, "?"})
    return ["identifier", "semantic", *srcs, "all"]


def in_group(row: dict, group: str) -> bool:
    return group == "all" or group in (row["type"], row.get("source"))


def summary(rows: list[dict]) -> dict[str, dict[str, float]]:
    """Mean of each metric by question type and by corpus, plus 'all'."""
    out = {}
    for group in groups(rows):
        sel = [r for r in rows if in_group(r, group)]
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
    """Questions whose mean score changed against an earlier run, then a count."""
    old = {r["id"]: r for r in before["rows"]}
    lines = ["| id | before | after | change |", "|---|---:|---:|---:|"]
    same = 0
    for r in sorted(rows, key=lambda r: r["id"]):
        if r["id"] in old:
            a, b = mean_score(old[r["id"]]), mean_score(r)
            if abs(b - a) < 0.005:
                same += 1
                continue
            mark = " up" if b > a else " **down**"
            lines.append(f"| {r['id']} | {a:.2f} | {b:.2f} | {b - a:+.2f}{mark} |")
    lines.append(f"\n{same} questions unchanged.")
    return lines


def compare_groups(rows: list[dict], before_rows: list[dict]) -> list[str]:
    """Recall and passed count per group, before and after."""
    old = {r["id"]: r for r in before_rows}
    lines = [
        "| group | recall before | recall after | passed before | passed after |",
        "|---|---:|---:|---:|---:|",
    ]
    for g in groups(rows):
        now = [r for r in rows if in_group(r, g)]
        was = [old[r["id"]] for r in now if r["id"] in old]
        rec = [
            summary(x).get("all", {}).get("Contextual Recall") if x else None for x in (was, now)
        ]
        lines.append(f"| {g} | {fmt(rec[0])} | {fmt(rec[1])} | {passed(was)} | {passed(now)} |")
    return lines


def passed(rows: list[dict]) -> str:
    """Test cases where every metric reaches DeepEval's default threshold, 0.5."""
    ok = sum(1 for r in rows if all((v or 0) >= 0.5 for v in r["scores"].values()))
    return f"{ok}/{len(rows)}"


def fmt(v) -> str:
    return "-" if v is None else f"{v:.2f}"


def evidence_found(q, passages) -> bool:
    ev = squash(q.evidence)
    return bool(ev) and any(ev in squash(c.text) for c in passages)


def dry_run(questions, contexts, args) -> None:
    """Free: where the golden evidence lands, per question or per group."""
    if len(questions) <= 20:
        for q in questions:
            passages = contexts[q.id]
            hit = "yes" if evidence_found(q, passages) else "no"
            print(f"\n=== {q.id} ({q.type}) {q.question}")
            print(f"  {len(passages)} passages; golden evidence in them: {hit}")
            for i, c in enumerate(passages, 1):
                print(f"  {'*' if c.doc in q.relevant_docs else ' '}{i}. {c.doc}")
        print("\n* = document the golden set marks as relevant.")
    else:
        one = contexts
        if args.chunks_per_doc != 1:
            one = an.retrieve_contexts(questions, chunks_per_doc=1)
        rows = [
            {
                "type": q.type,
                "source": q.source,
                "doc": any(c.doc in q.relevant_docs for c in contexts[q.id]),
                "one": evidence_found(q, one[q.id]),
                "now": evidence_found(q, contexts[q.id]),
            }
            for q in questions
        ]
        n = args.chunks_per_doc
        print(f"\n{len(questions)} questions ({args.set}). How often the golden evidence")
        print("text is inside the passages the generator would read:\n")
        head = "| group | questions | relevant doc in top 5 | evidence 1 chunk"
        print(f"{head} | evidence {n} chunks |")
        print("|---|---:|---:|---:|---:|")
        for g in groups(rows):
            sel = [r for r in rows if in_group(r, g)]
            c = [sum(r[k] for r in sel) for k in ("doc", "one", "now")]
            print(f"| {g} | {len(sel)} | {c[0]} | {c[1]} | {c[2]} |")
        print("\nThe evidence check is literal text matching, not recall: a paraphrased")
        print("answer can score recall 1 with 'no' here (q004, q022, q027 in the dev set).")
    print("Dry run: no API calls. Write your prediction, then run without --dry-run.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--judge", default="gpt-6-luna")
    p.add_argument("--faithfulness", default="geval", choices=["geval", "builtin"])
    p.add_argument("--eur-per-usd", type=float, default=0.86)
    p.add_argument("--chunks-per-doc", type=int, default=an.CHUNKS_PER_DOC)
    p.add_argument("--compare", type=Path, help="earlier runs/ex07-dataset-*.json to diff against")
    p.add_argument("--set", default="dev", choices=["dev", "holdout"])
    p.add_argument("--batch", type=int, default=10)
    p.add_argument("--concurrency", type=int, default=4)
    args = p.parse_args()

    questions = select(gs.load(), args.set)
    types = {q.id: q.type for q in questions}
    sources = {q.id: q.source for q in questions}
    contexts = an.retrieve_contexts(questions, chunks_per_doc=args.chunks_per_doc)
    if args.dry_run:
        dry_run(questions, contexts, args)
        return

    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set: run lab-openai first")
    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    import openai
    from deepeval import evaluate
    from deepeval.dataset import EvaluationDataset
    from deepeval.evaluate.configs import AsyncConfig, DisplayConfig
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
    RUNS.mkdir(exist_ok=True)
    part = partial_path(args.set, args.chunks_per_doc, args.faithfulness)
    rows = load_partial(part)
    done = {r["id"] for r in rows}
    todo = [tc for tc in dataset.test_cases if tc.name not in done]
    if done:
        print(f"Resuming: {len(done)} already scored in {part.name}, {len(todo)} to go.")
    groups_of = batches(todo, args.batch)
    for i, batch in enumerate(groups_of, 1):
        for attempt in range(1, 4):
            try:
                result = evaluate(
                    test_cases=batch,
                    metrics=metrics,
                    async_config=AsyncConfig(max_concurrent=args.concurrency),
                    display_config=DisplayConfig(print_results=False, show_indicator=True),
                )
                break
            except (openai.APIConnectionError, openai.APITimeoutError) as e:
                if attempt == 3:
                    raise SystemExit(
                        f"Batch {i} failed 3 times ({e}). {len(rows)} cases are saved in "
                        f"{part.name}: run the same command again to resume."
                    ) from e
                wait = 15 * attempt
                print(f"Batch {i}: {type(e).__name__}, retrying in {wait} s", file=sys.stderr)
                time.sleep(wait)
        new = rows_from(result, types, sources)
        with part.open("a", encoding="utf-8") as f:
            for r in new:
                f.write(json.dumps(r) + "\n")
        rows += new
        print(f"Batch {i}/{len(groups_of)} saved ({len(rows)}/{len(dataset.test_cases)}).")
    rows = sorted(rows, key=lambda r: r["id"])
    summ = summary(rows)

    print("\n| group | " + " | ".join(METRICS) + " | passed |")
    print("|---|" + "---:|" * (len(METRICS) + 1))
    for group, means in summ.items():
        sel = [r for r in rows if in_group(r, group)]
        cells = " | ".join(fmt(means.get(m)) for m in METRICS)
        print(f"| {group} | {cells} | {passed(sel)} |")

    shown = sorted(rows, key=mean_score)
    if len(rows) > 20:
        shown = [r for r in shown if mean_score(r) < 1]
        print(f"\n{len(rows) - len(shown)} questions score 1.00 on every metric; the rest:")
    print("\n| id | type | corpus | " + " | ".join(METRICS) + " | mean |")
    print("|---|---|---|" + "---:|" * (len(METRICS) + 1))
    for r in shown:
        cells = " | ".join(fmt(r["scores"].get(m)) for m in METRICS)
        print(f"| {r['id']} | {r['type']} | {r['source']} | {cells} | {mean_score(r):.2f} |")

    print("\nThe three worst:")
    for r in worst(rows):
        print(f"\n{r['id']} ({r['type']})  mean {mean_score(r):.2f}")
        for m in METRICS:
            if (r["scores"].get(m) or 0) < 1:
                print(f"  {m} {fmt(r['scores'].get(m))}: {r['reasons'].get(m)}")

    if args.compare:
        before = json.loads(args.compare.read_text(encoding="utf-8"))
        print(f"\nAgainst {args.compare.name} (chunks per doc {before.get('chunks_per_doc', 1)}):")
        print("\n".join(compare(rows, before)))
        print()
        print("\n".join(compare_groups(rows, before["rows"])))
        print("\n| all questions | before | after |\n|---|---:|---:|")
        for m in METRICS:
            print(f"| {m} | {fmt(before['summary']['all'].get(m))} | {fmt(summ['all'].get(m))} |")
        print(f"| passed (all metrics >= 0.5) | {passed(before['rows'])} | {passed(rows)} |")

    stamp = f"{dt.datetime.now():%Y%m%d-%H%M%S}"
    out = RUNS / f"ex07-dataset-{args.set}-c{args.chunks_per_doc}-{stamp}.json"
    data = {
        "judge": args.judge,
        "set": args.set,
        "chunks_per_doc": args.chunks_per_doc,
        "faithfulness": args.faithfulness,
        "generation_eur": gen_eur,
        "summary": summ,
        "rows": rows,
    }
    out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    part.unlink(missing_ok=True)
    print(f"\nGeneration cost this run: {gen_eur:.4f} EUR (cached answers are free).")
    print(f"Full results: {out.relative_to(P1.parents[1])}")


if __name__ == "__main__":
    main()
