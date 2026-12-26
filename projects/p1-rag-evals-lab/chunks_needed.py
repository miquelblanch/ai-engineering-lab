"""How many chunks per document does the answer need to reach the model?

Free: search only, no answers and no judge. The golden set keeps a verbatim quote
(`evidence`) with the fact that answers each question. This looks for the first
number of chunks per document at which that quote is among the passages.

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

import answer as an  # noqa: E402
import golden_set as gs  # noqa: E402
import retrieval as rt  # noqa: E402

DEPTH = 20
MAX_CHUNKS = 10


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


def summary(rows: Sequence[int | None]) -> str:
    lines = ["chunks per document   questions whose evidence arrives"]
    for n in range(1, MAX_CHUNKS + 1):
        now = "  <-- now" if n == an.CHUNKS_PER_DOC else ""
        lines.append(f"{n:19}   {sum(r is not None and r <= n for r in rows)}/{len(rows)}{now}")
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
    rows = []
    for q in questions:
        hits = [bm25.search(q.question), dense.search(q.question)]
        docs = rt.rrf([rt.to_doc_ranking(h, DEPTH) for h in hits])[: an.TOP_K]
        if args.id:
            print(show(q, hits, docs))
        rows.append(needed(q, hits, docs))
    if args.all:
        print(summary(rows))


if __name__ == "__main__":
    main()
