"""Compare two embedding models on the P1 golden set.

Usage:
    uv run python projects/p1-rag-evals-lab/compare_embeddings.py [options]

    --baseline bge-m3                  current model
    --candidate qwen3-embedding:0.6b   the challenger
    --ollama-url URL                   default http://localhost:11434

Runs eval_retrieval.py's evaluation once per model, so only the model
changes. The verdict uses the MRR of dense search alone over all questions,
with a margin fixed before the first run. RRF is shown too, because it is
what the search engine really uses.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import eval_retrieval as ev  # noqa: E402
import retrieval as rt  # noqa: E402

MARGIN = 0.05  # fixed on 2026-12-25, before any run
SYSTEMS = ["dense", "rrf"]


def verdict(baseline: str, candidate: str, mrr_baseline: float, mrr_candidate: float) -> str:
    diff = round(mrr_candidate - mrr_baseline, 6)
    if abs(diff) < MARGIN:
        return f"No clear winner: the difference ({diff:+.3f}) is smaller than {MARGIN}."
    return f"{candidate if diff > 0 else baseline} wins by a wide margin ({abs(diff):.3f} MRR)."


def moves(base: dict, cand: dict, system: str = "dense") -> dict[str, list[str]]:
    """Questions whose first relevant document goes up, goes down or stays."""
    out: dict[str, list[str]] = {"up": [], "down": [], "same": []}
    for b, c in zip(base["questions"], cand["questions"], strict=True):
        assert b["id"] == c["id"]
        before = b["first_hit"][system] or float("inf")
        after = c["first_hit"][system] or float("inf")
        out["up" if after < before else "down" if after > before else "same"].append(b["id"])
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--baseline", default="bge-m3")
    p.add_argument("--candidate", default="qwen3-embedding:0.6b")
    p.add_argument("--ollama-url", default="http://localhost:11434")
    p.add_argument("--corpus", type=Path, default=rt.DEFAULT_CORPUS)
    args = p.parse_args()

    runs = {}
    for model in (args.baseline, args.candidate):
        print(f"\n{model}", file=sys.stderr)
        embedder = rt.ollama_embedder(model, args.ollama_url)
        runs[model] = ev.run(SYSTEMS, 20, embedder, args.corpus, model)
        runs[model]["summary"] = ev.summarise(runs[model])

    ev.RUNS.mkdir(exist_ok=True)
    out = ev.RUNS / f"p1-embeddings-{dt.datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps(runs, indent=2) + "\n", encoding="utf-8")

    print("| Model | Search | MRR (identifier) | MRR (semantic) | MRR (all) | recall@5 (all) |")
    print("|---|---|---:|---:|---:|---:|")
    for model, run in runs.items():
        for system in SYSTEMS:
            s = run["summary"][system]
            cells = [s["identifier"]["MRR"], s["semantic"]["MRR"], s["all"]["MRR"]]
            cells.append(s["all"]["recall@5"])
            print(f"| {model} | {system} | " + " | ".join(f"{c:.3f}" for c in cells) + " |")

    base, cand = runs[args.baseline], runs[args.candidate]
    moved = moves(base, cand)
    print(f"\nDense search, {args.candidate} against {args.baseline}:")
    for label, ids in moved.items():
        print(f"  {label}: {len(ids)}" + (f"  {' '.join(ids)}" if label != "same" else ""))
    mrr = [r["summary"]["dense"]["all"]["MRR"] for r in (base, cand)]
    print("\n" + verdict(args.baseline, args.candidate, *mrr))
    print(f"\nFull results: {out.relative_to(rt.REPO_ROOT)}")


if __name__ == "__main__":
    main()
