"""Hand labels to calibrate the correctness judges: 20 answers, labelled blind.

Exercise 5 left 10 labels, too few to say how far a judge can be trusted. This
adds 20, for 30 in all. No Traefik, Immich or Home Assistant knowledge needed:
each screen shows a question, its reference answer and the generated answer,
and asks one thing: does the answer say everything the reference says, without
contradicting it? So the labels measure agreement with the reference, not
technical truth. If a reference is wrong, the label is wrong with it.

No judge has scored these answers for correctness, and nothing about earlier
scores is shown: a label changed after seeing the judge inflates the agreement.

The 20 questions are a random draw (seed 30, 10 identifier + 10 semantic) from
the golden set, minus the 10 already labelled and the 10 I voted on in
chat_compare.py. The answers are gpt-6-luna over the top 5 documents, 3 chunks
each. The earlier 10 used 1 chunk per document.

    --dry-run   free: lists the 20 questions, no API calls, no Ollama.
    (no flag)   generates the missing answers, then asks for the labels. Every
                label is saved as it is typed: run it again to resume.
    --round 2   labels the same answers again, another day, in another order and
                without showing the first labels, then compares me with myself.
                If I don't agree with myself, no judge can agree with me.

Run from the repo root (load the key first with lab-openai):
    uv run python projects/p1-rag-evals-lab/label_answers.py --dry-run
    uv run python projects/p1-rag-evals-lab/label_answers.py
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import answer as an  # noqa: E402
import golden_set as gs  # noqa: E402
import retrieval as rt  # noqa: E402

# Drawn once and frozen, so an edit to the golden set can't change the sample.
IDS = (
    "q006 q008 q013 q023 q024 q025 q029 q036 q039 q041 "
    "q047 q048 q059 q074 q079 q088 q090 q091 q097 q100"
).split()
ANSWERS = an.RUNS / "judge-answers.jsonl"
LABELS = an.RUNS / "judge-labels.json"
ROUND_2 = an.RUNS / "judge-labels-round2.json"
FIRST = HERE / "judge_labels.json"  # the committed first round
# I read the judge's reasons for these five before round 2, so they are not blind.
SEEN = "q024 q025 q048 q059 q079".split()

KEYS = {"y": ("ok", ""), "m": ("wrong", "missing"), "c": ("wrong", "contradicts")}
HELP = (
    "  y  yes, it says everything the reference says (extra details are fine)\n"
    "  m  no, something in the reference is missing (also if it says it doesn't know)\n"
    "  c  no, it contradicts the reference\n"
    "  b  back to the previous one\n"
    "  q  save and stop"
)


def generate(questions: list[gs.Question], path: Path = ANSWERS) -> list[dict]:
    """The generated answers, frozen in one file: labels and judges see the same text."""
    if path.is_file():
        rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]
        if [r["id"] for r in rows] == [q.id for q in questions]:
            return rows
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set: run lab-openai first")
    import openai

    contexts = an.retrieve_contexts(questions)
    answerer = an.Answerer(openai.OpenAI(), cache=rt.DEFAULT_CACHE / "answers.jsonl")
    rows = []
    for i, q in enumerate(questions, 1):
        res = answerer.answer(an.build_prompt(q.question, contexts[q.id]))
        if res["status"] != "completed" or not res["answer"]:
            raise SystemExit(f"{q.id}: incomplete answer ({res['status']}), nothing saved")
        rows.append(
            {
                "id": q.id,
                "type": q.type,
                "question": q.question,
                "golden_answer": q.answer,
                "answer": res["answer"],
            }
        )
        print(f"answer {i}/{len(questions)} ready", file=sys.stderr)
    path.parent.mkdir(exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return rows


def load_labels(path: Path) -> dict[str, dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def label(rows: list[dict], path: Path, ask=input, show=print) -> dict[str, dict]:
    """Ask for each missing label. Saves after every key press."""
    labels = load_labels(path)
    i = next((n for n, r in enumerate(rows) if r["id"] not in labels), len(rows))
    while i < len(rows):
        r = rows[i]
        show(f"\n{'=' * 78}\n[{i + 1}/{len(rows)}] {r['question']}")
        show(f"\n--- Reference ---\n{r['golden_answer']}")
        show(f"\n--- Answer ---\n{r['answer']}")
        show(f"\nDoes the answer say everything the reference says?\n{HELP}")
        key = ""
        while key not in (*KEYS, "b", "q"):
            key = ask("> ").strip().lower()
        if key == "q":
            break
        if key == "b":
            i = max(i - 1, 0)
            continue
        verdict, why = KEYS[key]
        labels[r["id"]] = {"label": verdict, "why": why}
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(labels, indent=2) + "\n", encoding="utf-8")
        i += 1
    return labels


def summary(rows: list[dict], labels: dict[str, dict]) -> str:
    """One line per label, short enough to paste into the chat."""
    lines = []
    for r in rows:
        if r["id"] in labels:
            x = labels[r["id"]]
            lines.append(f"{r['id']} {x['label']} {x['why']}".rstrip())
    ok = sum(x["label"] == "ok" for x in labels.values())
    return "\n".join([*lines, f"{len(lines)}/{len(rows)} labelled, {ok} ok"])


def compare_rounds(first: dict[str, dict], second: dict[str, dict]) -> str:
    """How often I agree with myself, apart for the answers whose score I had seen."""

    def same(ids: list[str]) -> str:
        return f"{sum(first[i]['label'] == second[i]['label'] for i in ids)}/{len(ids)}"

    ids = sorted(second)
    changed = [i for i in ids if first[i]["label"] != second[i]["label"]]
    lines = [
        "Me against myself, round 1 against round 2:",
        f"  blind answers:           {same([i for i in ids if i not in SEEN])}",
        f"  judge's score seen:      {same([i for i in ids if i in SEEN])}",
    ]
    lines += [f"  {i}: {first[i]['label']} -> {second[i]['label']}" for i in changed]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--round", type=int, choices=[1, 2], default=1)
    args = p.parse_args()

    questions = an.pick(gs.load(), IDS)
    if args.dry_run:
        for q in questions:
            print(f"{q.id}  {q.type:10}  {q.source:14}  {q.question}")
        print(f"\n{len(questions)} questions. Dry run: no API calls.")
        return
    rows = generate(questions)
    if args.round == 1:
        print("\n" + summary(rows, label(rows, LABELS)))
        return
    random.Random(2).shuffle(rows)
    second = label(rows, ROUND_2)
    if len(second) < len(rows):
        print(f"\n{len(second)}/{len(rows)} labelled. Run the same command to go on.")
        return
    first = json.loads(FIRST.read_text(encoding="utf-8"))["labels"]
    print("\n" + summary(sorted(rows, key=lambda r: r["id"]), second))
    print("\n" + compare_rounds(first, second))


if __name__ == "__main__":
    main()
