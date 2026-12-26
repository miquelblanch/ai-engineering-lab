"""Settle the answers where my two labelling rounds disagree, one fact at a time.

Round 2 of label_answers.py flipped 5 of my 20 labels. "Does it say everything?"
asks for several checks at once, and it is easy to skip one. Here each reference
is split into its separate facts and every screen asks one small question: is
this fact in the answer? The label then follows from the rule, not from an
overall impression: ok only if every fact is there and nothing contradicts them.

Neither my earlier labels nor the judge's scores are shown. "Not sure" is a
valid answer: those are looked at together instead of guessed.

    (no flag)   the 5 answers whose label changed between rounds.
    --all       the other 15 as well, so all 20 labels come from the same method.

Free: no API calls. Every answer is saved as it is finished; run it again to
resume. Run from the repo root:
    uv run python projects/p1-rag-evals-lab/settle_labels.py
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import answer as an  # noqa: E402
import golden_set as gs  # noqa: E402
import label_answers as la  # noqa: E402

ROUND_1 = la.FIRST
ROUND_2 = HERE / "judge_labels_round2.json"
SETTLED = an.RUNS / "judge-labels-settled.json"

# Each reference answer, split by hand without adding anything to it.
FACTS = {
    "q006": ["only containers with a certain label", "the label is traefik.enable=true"],
    "q008": ["it responds HTTP 429 (Too Many Requests)"],
    "q013": ["it is the status code /ping returns during a graceful shutdown", "default: 503"],
    "q023": ["set watch to true", "on the file provider"],
    "q024": ["it checks every 30s by default", "the default timeout is 5s"],
    "q025": ["use a circuit breaker middleware", "with a NetworkErrorRatio expression"],
    "q029": ["use the chain middleware"],
    "q036": [
        "run pg_dump inside the immich_postgres container with docker exec",
        "with --clean --if-exists",
        "passing the database name and the username",
        "piped to gzip",
    ],
    "q039": ["a comma-separated list", "of IPs"],
    "q041": [
        "set IMMICH_IGNORE_MOUNT_CHECK_ERRORS=true",
        "warning: the checks usually point to a real problem",
    ],
    "q047": ["2283 for the server", "3003 for machine learning"],
    "q048": ["it is required for OAuth login", "from the iOS and Android apps"],
    "q059": ["no, there is no need to re-encode", "new jobs use the GPU"],
    "q074": [
        "include_dir_named maps each filename to its content",
        "include_dir_merge_named merges all files into one dictionary",
    ],
    "q079": ["it is a pre-shared key", "32 bytes in base64", "for the native API encryption"],
    "q088": ["404s", "HTML pages", "service worker files", "/api/ or /auth/ responses"],
    "q090": ["use packages"],
    "q091": ["the default mode is single", "the new run is skipped", "a warning is logged"],
    "q097": ["use ZHA", "with a compatible Zigbee coordinator"],
    "q100": ["yes, the Automatic backup event entity", "event.backup_automatic_backup"],
}


def flipped(first: dict[str, dict], second: dict[str, dict]) -> list[str]:
    return [i for i in sorted(first) if first[i]["label"] != second[i]["label"]]


def verdict(facts: list[str], contradicts: str) -> str:
    """The rule: a missing fact or a contradiction decides, then any doubt."""
    if "n" in facts or contradicts == "y":
        return "wrong"
    return "unsure" if "?" in [*facts, contradicts] else "ok"


def ask_key(prompt: str, ask) -> str:
    key = ""
    while key not in ("y", "n", "?", "q"):
        key = ask(f"{prompt}  [y / n / ? = not sure / q = stop]: ").strip().lower()
    return key


def settle(rows: list[dict], path: Path, ask=input, show=print) -> dict[str, dict]:
    """One screen per answer, one key per fact. Saves after each answer."""
    done = la.load_labels(path)
    todo = [r for r in rows if r["id"] not in done]
    for i, r in enumerate(todo, 1):
        show(f"\n{'=' * 78}\n[{i}/{len(todo)}] {r['question']}")
        show(f"\n--- Reference ---\n{r['golden_answer']}")
        show(f"\n--- Answer ---\n{r['answer']}")
        show("\nIs each fact in the answer? Other words are fine if they mean the same.")
        keys = []
        for n, fact in enumerate(FACTS[r["id"]], 1):
            keys.append(ask_key(f"  {n}. {fact}", ask))
            if keys[-1] == "q":
                return done
        contradicts = ask_key("  Does the answer contradict the reference?", ask)
        if contradicts == "q":
            return done
        done[r["id"]] = {
            "label": verdict(keys, contradicts),
            "facts": "".join(keys),
            "contradicts": contradicts,
        }
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(done, indent=2) + "\n", encoding="utf-8")
    return done


def summary(ids: list[str], done: dict[str, dict]) -> str:
    lines = [
        f"{i} {done[i]['label']}  facts {done[i]['facts']}  contradicts {done[i]['contradicts']}"
        for i in sorted(ids)
        if i in done
    ]
    return "\n".join([*lines, f"{len(lines)}/{len(ids)} settled"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--all", action="store_true")
    args = p.parse_args()

    if not la.ANSWERS.is_file():
        raise SystemExit(f"no {la.ANSWERS.name}: run this on the machine that has the answers")
    first, second = (
        json.loads(f.read_text(encoding="utf-8"))["labels"] for f in (ROUND_1, ROUND_2)
    )
    ids = la.IDS if args.all else flipped(first, second)
    rows = [r for r in la.generate(an.pick(gs.load(), la.IDS)) if r["id"] in ids]
    random.Random(3).shuffle(rows)
    print("\n" + summary(ids, settle(rows, SETTLED)))


if __name__ == "__main__":
    main()
