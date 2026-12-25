"""Check local Ollama models before using them as DeepEval models.

DeepEval's OllamaModel asks for JSON with the answer's schema (Ollama's
`format`). This script checks, for each model given, that the schema is
respected and how fast it generates on this machine, with the same call
DeepEval makes: 3 short prompts, temperature 0.

    uv run python projects/p1-rag-evals-lab/check_ollama.py muse-glimmer-1.5:30b

Run one model at a time when they are large (`ollama stop MODEL` between runs),
so two never share the memory. --think sets Ollama's reasoning (true, false,
or low/medium/high); tokens/s counts reasoning tokens too.

For each model it prints valid JSON n/3, generation speed (tokens per second,
from Ollama's own eval_count / eval_duration), load time of the first call and
total seconds. Nothing leaves the machine.
"""

from __future__ import annotations

import argparse
import time

from pydantic import BaseModel, ValidationError

PROMPTS = [
    "Write one question a user could ask about Traefik's forwardAuth middleware, "
    "and its answer in one sentence.",
    "Write one question about how often Traefik renews Let's Encrypt certificates, "
    "and its answer in one sentence.",
    "Write one question about Home Assistant automatic backups, and its answer in one sentence.",
]


class QA(BaseModel):
    question: str
    answer: str


def check(client, model: str, num_ctx: int, think=None) -> dict:
    ok, tokens, gen_s, load_s = 0, 0, 0.0, 0.0
    start = time.monotonic()
    for i, prompt in enumerate(PROMPTS):
        r = client.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            format=QA.model_json_schema(),
            options={"temperature": 0, "num_ctx": num_ctx},
            **({} if think is None else {"think": think}),
        )
        try:
            QA.model_validate_json(r.message.content)
            ok += 1
        except ValidationError:
            print(f"  {model} prompt {i + 1}: not valid JSON: {r.message.content[:120]!r}")
        tokens += r.eval_count or 0
        gen_s += (r.eval_duration or 0) / 1e9
        if i == 0:
            load_s = (r.load_duration or 0) / 1e9
    return {
        "model": model,
        "valid": f"{ok}/{len(PROMPTS)}",
        "tok_s": tokens / gen_s if gen_s else 0.0,
        "load_s": load_s,
        "total_s": time.monotonic() - start,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("models", nargs="+")
    p.add_argument("--url", default="http://localhost:11434")
    p.add_argument("--num-ctx", type=int, default=8192)
    p.add_argument("--think", help="true, false, low, medium or high; unset = model default")
    args = p.parse_args()

    import ollama

    client = ollama.Client(host=args.url)
    think = None
    if args.think:
        think = {"true": True, "false": False}.get(args.think.lower(), args.think.lower())
    rows = [check(client, m, args.num_ctx, think) for m in args.models]
    print("\n| model | valid JSON | tokens/s | first load (s) | total (s) |")
    print("|---|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['model']} | {r['valid']} | {r['tok_s']:.1f} | {r['load_s']:.1f} "
            f"| {r['total_s']:.1f} |"
        )


if __name__ == "__main__":
    main()
