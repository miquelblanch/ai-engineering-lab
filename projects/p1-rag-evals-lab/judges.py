"""Which model should be the judge? One exam, one rule fixed before measuring.

Every candidate scores the same 80 answers (planted_errors.py --set confirm),
whose truth is known by construction. This file holds the candidates, and run on
its own it compares the results saved so far. It never calls a model.

The rule, written before any candidate took the exam:

    1. To qualify, at the 0.9 pass mark: catch at least 36 of the 40 damaged
       answers, pass at least 38 of the 40 good ones, and take 15 s or less per
       answer (median), so that 100 answers fit in 25 minutes.
    2. Among those that qualify, 3 verdicts or fewer behind the best is a tie:
       80 answers can't tell such judges apart.
    3. Ties go to the lowest price. At the same price, to a model that is not
       the one writing the answers, so that nobody marks their own work.

Each model runs with its provider's default reasoning, as the first judge did.
One exception, set before the local model took the exam: it runs with --think low,
because its own default is the highest level, far too slow for rule 1.

DeepSeek was looked at and left out: deepseek-flash costs 0.15 / 0.60 off-peak
(0.30 / 1.20 at peak hours), more than gpt-6-luna, which got 80 of 80 right. By
rules 2 and 3 a dearer judge can't be chosen over that.

Prices are USD per million tokens (input, output), read on 2026-12-26 from:
    https://developers.openai.com/api/docs/pricing
    https://platform.claude.com/docs/en/about-claude/pricing
    https://aistudio.google.com/docs/pricing
    https://api-docs.deepseek.com/quick_start/pricing/

    uv run python projects/p1-rag-evals-lab/judges.py
"""

from __future__ import annotations

import json
import os
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "exercises"))

import answer as an  # noqa: E402
import ex08_synthetic as ex8  # noqa: E402

LOCAL = "muse-glimmer-1.5:30b"
LOCAL_THINK = "low"
# model id -> (provider, USD per million input tokens, output tokens)
JUDGES = {
    "gpt-6-luna": ("openai", 0.10, 0.50),
    "gpt-6.1-terra": ("openai", 1.00, 5.00),
    "claude-haiku-5-5": ("anthropic", 0.10, 0.50),
    "claude-sonnet-5-6": ("anthropic", 2.00, 10.00),
    # Promotional price: 1.50 / 7.50 from 2027-01-01.
    "gemini-3.8-flash": ("google", 0.75, 3.75),
    LOCAL: ("ollama", 0.0, 0.0),
}
KEYS = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "google": "GOOGLE_API_KEY",
}

PASS_MARK = 0.9
MIN_CAUGHT, MIN_PASSED, MAX_SECONDS, TIE = 36, 38, 15.0, 3
EXAM_SIZE = 80


def build(name: str):
    """The DeepEval model for a candidate. Stops if its key is missing."""
    provider, price_in, price_out = JUDGES[name]
    if provider == "ollama":
        raise ValueError("local judges are built from the --ollama options")
    if not os.environ.get(KEYS[provider]):
        raise SystemExit(f"{KEYS[provider]} is not set: load the {provider} key first")
    from deepeval.models import AnthropicModel, GeminiModel, OpenAIModel
    from deepeval.models.llms import constants as c

    cls, registry = {
        "openai": (OpenAIModel, c.OPENAI_MODELS_DATA),
        "anthropic": (AnthropicModel, c.ANTHROPIC_MODELS_DATA),
        "google": (GeminiModel, c.GEMINI_MODELS_DATA),
    }[provider]
    if name not in registry:  # newer than this DeepEval release
        registry[name] = c.make_model_data(
            supports_log_probs=False,
            supports_multimodal=True,
            supports_structured_outputs=True,
            supports_json=True,
            supports_temperature=False,
            input_price=price_in / 1e6,
            output_price=price_out / 1e6,
        )
    return cls(model=name)


def score(name: str, saved: list[dict]) -> dict:
    """One candidate's exam: `saved` rows carry id, score, cost_usd and seconds."""
    good = [r for r in saved if r["id"].split("-")[1] in ("intact", "padded")]
    bad = [r for r in saved if r not in good]
    times = [r["seconds"] for r in saved if r.get("seconds") is not None]
    caught = sum(r["score"] < PASS_MARK for r in bad)
    passed = sum(r["score"] >= PASS_MARK for r in good)
    seconds = statistics.median(times) if times else None
    return {
        "name": name,
        "caught": caught,
        "passed": passed,
        "right": caught + passed,
        "seconds": seconds,
        "usd_1000": 1000 * sum(r.get("cost_usd") or 0 for r in saved) / len(saved),
        # Runs saved before times were recorded count as fast enough.
        "qualifies": caught >= MIN_CAUGHT
        and passed >= MIN_PASSED
        and (seconds is None or seconds <= MAX_SECONDS),
    }


def choose(results: list[dict], generator: str = an.DEFAULT_MODEL) -> dict | None:
    """The rule of the module docstring. None if nobody qualifies."""
    able = [r for r in results if r["qualifies"]]
    if not able:
        return None
    top = max(r["right"] for r in able)
    tied = [r for r in able if top - r["right"] <= TIE]
    return min(tied, key=lambda r: (sum(JUDGES[r["name"]][1:]), r["name"] == generator))


def exam_path(name: str, runs: Path = an.RUNS) -> Path:
    """Where planted_errors.py saves this candidate's exam."""
    saved = f"{name}-think-{LOCAL_THINK}" if name == LOCAL else name
    return runs / f"planted-confirm-{ex8.slug(saved)}.jsonl"


def load(runs: Path = an.RUNS) -> tuple[list[dict], list[str]]:
    """Results of the candidates with a complete exam, and the names still missing."""
    done, missing = [], []
    for name in JUDGES:
        path = exam_path(name, runs)
        rows = (
            [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]
            if path.is_file()
            else []
        )
        if len(rows) == EXAM_SIZE:
            done.append(score(name, rows))
        else:
            missing.append(name)
    return done, missing


def table(results: list[dict]) -> str:
    lines = [
        "| judge | errors caught | good passed | right | s per answer | USD per 1000 | qualifies |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in sorted(results, key=lambda r: -r["right"]):
        secs = "-" if r["seconds"] is None else f"{r['seconds']:.1f}"
        lines.append(
            f"| {r['name']} | {r['caught']}/40 | {r['passed']}/40 | {r['right']}/80 | {secs} "
            f"| {r['usd_1000']:.2f} | {'yes' if r['qualifies'] else 'no'} |"
        )
    return "\n".join(lines)


def main() -> None:
    results, missing = load()
    if not results:
        raise SystemExit("no complete exam yet: run planted_errors.py --set confirm first")
    print(table(results))
    if missing:
        print(f"\nNot run yet: {', '.join(missing)}")
    best = choose(results)
    print(f"\nChosen by the rule so far: {best['name'] if best else 'none qualifies'}")


if __name__ == "__main__":
    main()
