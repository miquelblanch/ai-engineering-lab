"""How many chunks per document does the answer need to reach the model?

Free: search only, no answers and no judge. The golden set keeps a verbatim quote
(`evidence`) with the fact that answers each question. This looks for the first
number of chunks per document at which that quote is among the passages.

`--all` keeps the 80 holdout questions of exercise 7 apart from the other 20, which
shaped earlier changes and include q008, the question that raised this one.

The rule, written on 2026-12-26 before running `--all` (5 chunks against 3):

    1. Free: at 5 chunks the evidence must arrive in at least MIN_GAIN more of the
       80 holdout questions than at 3. If not, 3 stays and nothing is paid.
    2. Paid: answer those 80 with 3 and with 5 and score them with the P1 judge.
       5 replaces 3 only if at least MIN_GAIN more answers pass, net of any lost.

    uv run --group p1 python projects/p1-rag-evals-lab/chunks_needed.py --id q008
    uv run --group p1 python projects/p1-rag-evals-lab/chunks_needed.py --all
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "exercises"))

import answer as an  # noqa: E402
import ex07_dataset as ex7  # noqa: E402
import golden_set as gs  # noqa: E402
import retrieval as rt  # noqa: E402

DEPTH = 20
MAX_CHUNKS = 10
CANDIDATE = 5
MIN_GAIN = 4


def squash(text: str) -> str:
    return " ".join(text.split())


def has_evidence(q: gs.Question, text: str) -> bool:
    return squash(q.evidence) in squash(text)


def order_in_doc(hits, doc: str) -> list[rt.Chunk]:
    """Chunks of `doc` in the order they are chosen: best position in any retriever."""
    best: dict[int, tuple[int, rt.Chunk]] = {}
    for h in hits:
        for pos, (c, _) in enumerate(h):
            if c.doc == doc and (c.n not in best or pos < best[c.n][0]):
                best[c.n] = (pos, c)
    return [c for _, c in sorted(best.values(), key=lambda v: v[0])]


def needed(q: gs.Question, hits, docs: Sequence[str]) -> int | None:
    """Fewest chunks per document that bring the evidence, None if none of them do."""
    places = [
        i for d in docs for i, c in enumerate(order_in_doc(hits, d), 1) if has_evidence(q, c.text)
    ]
    return min(places, default=None)


def show(q: gs.Question, hits, docs: Sequence[str]) -> str:
    lines = [q.question, f"looking for: {q.evidence}"]
    for d in docs:
        if d not in q.relevant_docs:
            continue
        lines += ["", d]
        for i, c in enumerate(order_in_doc(hits, d), 1):
            mark = "  <-- here" if has_evidence(q, c.text) else ""
            lines.append(f"  {i:2}. {c.text[:70]}{mark}")
    n = needed(q, hits, docs)
    lines += ["", f"chunks per document needed: {n or 'not reached'} (now: {an.CHUNKS_PER_DOC})"]
    return "\n".join(lines)


def arrived(rows: Sequence[dict], n: int) -> int:
    return sum(r["needed"] is not None and r["needed"] <= n for r in rows)


def summary(rows: Sequence[dict]) -> str:
    """`rows` carry id, holdout, needed and words (passage words at 1..MAX_CHUNKS)."""
    hold = [r for r in rows if r["holdout"]]
    rest = [r for r in rows if not r["holdout"]]
    lines = [
        f"{'chunks':>6}  {f'the {len(hold)}':>7}  {f'other {len(rest)}':>9}  {'words read':>10}"
    ]
    for n in range(1, MAX_CHUNKS + 1):
        words = sum(r["words"][n - 1] for r in rows) / len(rows)
        now = "  <-- now" if n == an.CHUNKS_PER_DOC else ""
        lines.append(f"{n:6}  {arrived(hold, n):7}  {arrived(rest, n):9}  {words:10.0f}{now}")
    gain = arrived(hold, CANDIDATE) - arrived(hold, an.CHUNKS_PER_DOC)
    then = "worth the paid test" if gain >= MIN_GAIN else f"{an.CHUNKS_PER_DOC} chunks stay"
    lines.append(
        f"\n{CANDIDATE} against {an.CHUNKS_PER_DOC}: {gain:+} of {len(hold)}, "
        f"the rule asks for {MIN_GAIN} or more: {then}"
    )
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--id", help="one question, chunk by chunk")
    which.add_argument("--all", action="store_true", help="the whole golden set")
    p.add_argument("--ollama-url", default="http://localhost:11434")
    args = p.parse_args()

    questions = [q for q in gs.load() if args.all or q.id == args.id]
    if not questions:
        raise SystemExit(f"no question with id {args.id}")
    chunks = rt.chunk_corpus(rt.load_corpus())
    bm25 = rt.BM25(chunks)
    dense = rt.DenseIndex(
        chunks,
        rt.ollama_embedder("bge-m3", args.ollama_url),
        rt.DEFAULT_CACHE / "embeddings-bge-m3.npz",
    )
    holdout = {q.id for q in ex7.select(gs.load(), "holdout")}
    rows = []
    for q in questions:
        hits = [bm25.search(q.question), dense.search(q.question)]
        docs = rt.rrf([rt.to_doc_ranking(h, DEPTH) for h in hits])[: an.TOP_K]
        if args.id:
            print(show(q, hits, docs))
            continue
        words = [
            sum(len(c.text.split()) for c in an.top_chunks_per_doc(hits, docs, n))
            for n in range(1, MAX_CHUNKS + 1)
        ]
        rows.append(
            {
                "id": q.id,
                "holdout": q.id in holdout,
                "needed": needed(q, hits, docs),
                "words": words,
            }
        )
    if args.all:
        print(summary(rows))


if __name__ == "__main__":
    main()
