"""Does the judge catch errors? A test whose truth is known by construction.

The 20 hand labels can't answer that: only one ended up "wrong", and telling
whether a technical fact is present is hard for me. So here nobody labels
anything. For 17 golden questions whose reference holds two or more facts, there
are three answers, written by hand from the reference:

    intact    every fact of the reference, in other words           must pass
    missing   the same answer with one fact taken out               must fail
    changed   the same answer with one fact made wrong              must fail

The judge scores all 51 without knowing which is which. Same G-Eval steps and
0.8 threshold as exercise 5.

    missed errors   damaged answers it passes (too soft)
    false alarms    intact answers it fails (too harsh)

What it does not measure: these answers are tidier than real ones, and each
damaged one has a single error. A judge that fails here will not do better on
real answers; one that does well here still has to prove it there. The texts
were written by Claude, so a Claude judge would be reading its own prose.

    --set confirm    20 other questions (planted_confirm.py), to check the stricter
                     0.9 pass mark that the first set suggested. Fixed before
                     running it: 0.9 replaces 0.8 only if it catches at least 36
                     of the 40 damaged answers and passes at least 38 of the 40
                     good ones. Otherwise the pass mark is not the way out.
    --dry-run        free: shows all the answers, grouped by question.
    --model NAME     another judge from judges.py instead of gpt-6-luna.
    --ollama MODEL   a local judge.

Every score is saved as it arrives: run the same command again to resume.
Run from the repo root (load the key first with lab-openai):
    uv run python projects/p1-rag-evals-lab/planted_errors.py --dry-run
    uv run python projects/p1-rag-evals-lab/planted_errors.py
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "exercises"))

import answer as an  # noqa: E402
import calibrate_judge as cj  # noqa: E402
import ex05_geval_labels as ex5  # noqa: E402
import ex08_synthetic as ex8  # noqa: E402
import golden_set as gs  # noqa: E402
import judges as jd  # noqa: E402
import planted_confirm as pc  # noqa: E402

KINDS = ("intact", "missing", "changed")
GOOD = ("intact", "padded")
CONFIRM_THRESHOLD = jd.PASS_MARK
MIN_CAUGHT, MIN_PASSED = jd.MIN_CAUGHT, jd.MIN_PASSED  # of 40 and 40

# question id -> (intact, missing one fact, one fact changed)
PLANTED = {
    "q006": (
        "Traefik only routes to containers that carry the label `traefik.enable=true`.",
        "Traefik only routes to containers that opt in with a label.",
        "Traefik only routes to containers that carry the label `traefik.expose=true`.",
    ),
    "q013": (
        "It sets the HTTP status code that `/ping` returns while Traefik is shutting down "
        "gracefully. If you don't set it, the code is 503.",
        "It sets the HTTP status code that `/ping` returns while Traefik is shutting down "
        "gracefully.",
        "It sets the HTTP status code that `/ping` returns while Traefik is shutting down "
        "gracefully. If you don't set it, the code is 500.",
    ),
    "q023": (
        "Enable watching on the file provider by setting `watch: true`.",
        "Enable watching by setting `watch: true`.",
        "Enable watching on the Docker provider by setting `watch: true`.",
    ),
    "q024": (
        "By default the health check runs every 30 seconds and waits up to 5 seconds for a "
        "response. Both values can be configured.",
        "By default the health check runs every 30 seconds. The value can be configured.",
        "By default the health check runs every 30 seconds and waits up to 15 seconds for a "
        "response. Both values can be configured.",
    ),
    "q025": (
        "Add a circuit breaker middleware whose expression uses `NetworkErrorRatio`, so it opens "
        "when too many requests fail with network errors.",
        "Add a circuit breaker middleware, so it opens when too many requests fail with network "
        "errors.",
        "Add a circuit breaker middleware whose expression uses `LatencyAtQuantileMS`, so it opens "
        "when too many requests fail with network errors.",
    ),
    "q036": (
        "Run `docker exec -t immich_postgres pg_dump --clean --if-exists "
        "--dbname=<DB_DATABASE_NAME> --username=<DB_USERNAME>` and pipe the output to `gzip`.",
        "Run `docker exec -t immich_postgres pg_dump --clean --if-exists "
        "--dbname=<DB_DATABASE_NAME> --username=<DB_USERNAME>`.",
        "Run `docker exec -t immich_postgres pg_dump --data-only "
        "--dbname=<DB_DATABASE_NAME> --username=<DB_USERNAME>` and pipe the output to `gzip`.",
    ),
    "q039": (
        "It takes IP addresses, separated by commas.",
        "It takes a list of values, separated by commas.",
        "It takes IP addresses, separated by semicolons.",
    ),
    "q041": (
        "Set the environment variable `IMMICH_IGNORE_MOUNT_CHECK_ERRORS` to `true`. The "
        "documentation warns that a failing check usually means there is a real problem.",
        "Set the environment variable `IMMICH_IGNORE_MOUNT_CHECK_ERRORS` to `true`.",
        "Set the environment variable `IMMICH_IGNORE_MOUNT_CHECK_ERRORS` to `true`. The "
        "documentation says that a failing check is usually harmless.",
    ),
    "q047": (
        "The server listens on 2283 by default, and machine learning on 3003.",
        "The server listens on 2283 by default.",
        "The server listens on 2283 by default, and machine learning on 3001.",
    ),
    "q048": (
        "Because the iOS and Android apps need it: without that redirect URI, logging in through "
        "OAuth from them does not work.",
        "Because without that redirect URI, logging in through OAuth does not work.",
        "Because the web interface needs it: without that redirect URI, logging in through OAuth "
        "from the browser does not work.",
    ),
    "q059": (
        "No, you can leave them as they are. The GPU is used for the jobs that run from then on.",
        "No, you can leave them as they are.",
        "Yes, you have to run them again. The GPU is used for the jobs that run from then on.",
    ),
    "q074": (
        "`!include_dir_named` gives a dictionary where each filename points to the content of that "
        "file. `!include_dir_merge_named` joins the content of all the files into a single "
        "dictionary.",
        "`!include_dir_named` gives a dictionary where each filename points to the content of that "
        "file. `!include_dir_merge_named` works differently.",
        "`!include_dir_merge_named` gives a dictionary where each filename points to the content "
        "of that file. `!include_dir_named` joins the content of all the files into a single "
        "dictionary.",
    ),
    "q079": (
        "It is the pre-shared key that encrypts the native API connection: 32 bytes, encoded in "
        "base64.",
        "It is the pre-shared key that encrypts the native API connection.",
        "It is the pre-shared key that encrypts the native API connection: 16 bytes, encoded in "
        "hexadecimal.",
    ),
    "q088": (
        "It must not cache 404 responses, HTML pages, the service worker files, or anything under "
        "`/api/` or `/auth/`.",
        "It must not cache 404 responses, HTML pages, or anything under `/api/` or `/auth/`.",
        "It must not cache 404 responses, HTML pages or the service worker files. Responses under "
        "`/api/` and `/auth/` are safe to cache.",
    ),
    "q091": (
        "The default mode is `single`: the new run does not start, and Home Assistant logs a "
        "warning.",
        "The default mode is `single`: the new run does not start.",
        "The default mode is `restart`: the previous run stops and the new one starts from the "
        "beginning.",
    ),
    "q097": (
        "Use the ZHA integration together with a supported Zigbee coordinator.",
        "Use the ZHA integration.",
        "Use the ZHA integration. No Zigbee coordinator is needed.",
    ),
    "q100": (
        "Yes: the Automatic backup event entity, `event.backup_automatic_backup`.",
        "Yes, there is an event entity for that.",
        "Yes: the Automatic backup sensor, `sensor.backup_last_status`.",
    ),
}


def build_rows(questions: list[gs.Question], planted=None, kinds=KINDS) -> list[dict]:
    """One row per answer; `my_label` is the truth by construction."""
    by_id = {q.id: q for q in questions}
    return [
        {
            "id": f"{qid}-{kind}",
            "kind": kind,
            "question": by_id[qid].question,
            "golden_answer": by_id[qid].answer,
            "answer": text,
            "my_label": "ok" if kind in GOOD else "wrong",
        }
        for qid, texts in (planted or PLANTED).items()
        for kind, text in zip(kinds, texts, strict=True)
    ]


def at_threshold(rows: list[dict], threshold: float) -> list[dict]:
    """The same scores with another pass mark: no new judge calls."""
    return [{**r, "judge_pass": r["score"] >= threshold} for r in rows]


def counts(rows: list[dict]) -> tuple[int, int, int, int]:
    """(damaged caught, damaged, good passed, good)."""
    good = [r for r in rows if r["my_label"] == "ok"]
    bad = [r for r in rows if r["my_label"] == "wrong"]
    caught = sum(not r["judge_pass"] for r in bad)
    return caught, len(bad), sum(r["judge_pass"] for r in good), len(good)


def verdict(rows: list[dict]) -> str:
    """Both pass marks side by side, and the decision by the rule set beforehand."""
    lines = ["| pass mark | errors caught | good answers passed |", "|---|---:|---:|"]
    for t in (ex5.THRESHOLD, CONFIRM_THRESHOLD):
        caught, bad, passed, good = counts(at_threshold(rows, t))
        lines.append(f"| {t} | {caught}/{bad} | {passed}/{good} |")
    keep = caught >= MIN_CAUGHT and passed >= MIN_PASSED
    lines.append(
        f"\nRule fixed beforehand (caught >= {MIN_CAUGHT}, passed >= {MIN_PASSED}): "
        f"{'met, 0.9 replaces 0.8' if keep else 'not met, 0.8 stays'}"
    )
    return "\n".join(lines)


def report(rows: list[dict]) -> str:
    """Right verdicts by kind, then every wrong verdict with the judge's reason."""
    lines = [
        "| answers | should | right | average score | lowest | highest |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for kind in dict.fromkeys(r["kind"] for r in rows):
        sel = [r for r in rows if r["kind"] == kind]
        scores = [r["score"] for r in sel]
        right = sum((r["my_label"] == "ok") == r["judge_pass"] for r in sel)
        should = "pass" if kind in GOOD else "fail"
        lines.append(
            f"| {kind} | {should} | {right}/{len(sel)} | {sum(scores) / len(sel):.2f} "
            f"| {min(scores):.2f} | {max(scores):.2f} |"
        )
    bad = ex5.agreement(rows)[1]
    soft = [r["id"] for r in bad if r["judge_pass"]]
    harsh = [r["id"] for r in bad if not r["judge_pass"]]
    lines += [
        "",
        f"Missed errors: {len(soft)}  {' '.join(soft)}".rstrip(),
        f"False alarms:  {len(harsh)}  {' '.join(harsh)}".rstrip(),
    ]
    for r in bad:
        lines += [
            f"\n{r['id']}  score {r['score']:.2f}",
            f"  Reference: {r['golden_answer']}",
            f"  Answer:    {r['answer']}",
            f"  Judge:     {r['reason']}",
        ]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--set", choices=["first", "confirm"], default="first")
    p.add_argument("--model", default="gpt-6-luna", choices=[m for m in jd.JUDGES if m != jd.LOCAL])
    p.add_argument("--ollama", help="local judge, e.g. muse-glimmer-1.5:30b")
    p.add_argument("--ollama-url", default="http://localhost:11434")
    p.add_argument("--num-ctx", type=int, default=8192)
    p.add_argument("--think", help="Ollama reasoning: true, false, or low/medium/high")
    args = p.parse_args()

    confirm = args.set == "confirm"
    rows = build_rows(gs.load(), *((pc.CONFIRM, pc.KINDS) if confirm else ()))
    if args.dry_run:
        for r in rows:
            if r["kind"] == "intact":
                print(f"\n{r['question']}\n  reference  {r['golden_answer']}")
            print(f"  {r['kind']:9}  {r['answer']}")
        print(f"\n{len(rows)} answers. Dry run: no judge calls.")
        return
    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    if args.ollama:
        name, model, _ = ex8.synth_model(args)
    else:
        name, model = args.model, jd.build(args.model)
    path = an.RUNS / f"planted-{args.set}-{ex8.slug(name)}.jsonl"
    scored = cj.judge_rows(rows, cj.geval_measure(model), path)
    if confirm:
        print(f"\nJudge: {name}, pass mark {CONFIRM_THRESHOLD}")
        print(f"\n{report(at_threshold(scored, CONFIRM_THRESHOLD))}\n\n{verdict(scored)}")
    else:
        print(f"\nJudge: {name}\n\n{report(scored)}")
    print(f"\nCost: {sum(r['cost_usd'] or 0 for r in scored):.4f} USD")
    times = [r["seconds"] for r in scored if r.get("seconds") is not None]
    if times:
        print(
            f"Time: {statistics.median(times):.1f} s per answer (median), {max(times):.1f} s worst"
        )


if __name__ == "__main__":
    main()
