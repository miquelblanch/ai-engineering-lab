"""Exercise 8 of the DeepEval course: synthetic goldens vs hand-written ones.

Can DeepEval's `Synthesizer` extend the golden set, for example for the
~30 private-vault questions? It writes 10 goldens from 3 Traefik documents
that already have hand-written questions, so each synthetic one can be set
against the questions written for the same text:

    acme.md          4 golden questions  -> 2 contexts
    forwardauth.md   3 golden questions  -> 2 contexts
    service.md       3 golden questions  -> 1 context

A context is two consecutive chunks of the corpus (the same chunker as the
retrieval harness). Per document, the first context starts at a chunk that
holds the evidence of a golden question ("golden" contexts: a duplicate is
likely), the second at the first chunk no golden question uses ("new"
contexts: the gap the synthesizer could fill). 5 contexts x 2 goldens = 10.

It uses `generate_goldens_from_contexts`, not `from_docs`: from_docs chunks and
embeds the files itself with an OpenAI embedder, while here the contexts are
fixed and visible in the dry run. Evolutions stay at DeepEval's default (one
random evolution per question); the type used is saved with each golden.

Output in runs/ (gitignored): ex08-synthetic-*.json with everything, and
ex08-synthetic-*.md, a table to label each golden by hand as keep (useful and
correct), duplicate (a golden question already covers it) or discard (vague
or wrong). Next to each one it shows the closest existing golden question by
word overlap, to help spot duplicates.

    --dry-run   free: shows the 5 contexts and the golden questions of each
                document, no API calls.
    --ollama MODEL   generate with a local Ollama model instead of gpt-6-luna
                     (same 5 contexts, nothing leaves the machine, no cost).
                     DeepEval passes Ollama the JSON schema of each answer.
    --think LEVEL    with --ollama: reasoning on (true), off (false) or a level
                     (low/medium/high, for models that take one). Unset keeps
                     the model's default.

Run from the repo root (load the key first with lab-openai):
    uv run python projects/p1-rag-evals-lab/exercises/ex08_synthetic.py --dry-run
    uv run python projects/p1-rag-evals-lab/exercises/ex08_synthetic.py
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
P1 = HERE.parent
RUNS = P1 / "runs"
sys.path.insert(0, str(P1))

import golden_set as gs  # noqa: E402
import retrieval as rt  # noqa: E402

TRAEFIK = "traefik/docs/content/reference"
DOCS = {
    f"{TRAEFIK}/install-configuration/tls/certificate-resolvers/acme.md": 2,
    f"{TRAEFIK}/routing-configuration/http/middlewares/forwardauth.md": 2,
    f"{TRAEFIK}/routing-configuration/http/load-balancing/service.md": 1,
}
PER_CONTEXT = 2
CONTEXT_CHUNKS = 2


def squash(text: str) -> str:
    return " ".join(text.split()).lower()


def pick_contexts(chunks, questions, docs: dict[str, int] = DOCS) -> list[dict]:
    """Per document: a 'golden' context, then a 'new' one if it asks for two."""
    out = []
    for doc, n in docs.items():
        mine = [c for c in chunks if c.doc == doc]
        evid = [squash(q.evidence) for q in questions if doc in q.relevant_docs and q.evidence]
        used = [i for i, c in enumerate(mine) if any(e in squash(c.text) for e in evid)]
        free = [i for i in range(len(mine)) if i not in used and i - 1 not in used]
        starts = [("golden", used[0] if used else 0)]
        if n > 1 and free:
            starts.append(("new", free[0]))
        for kind, i in starts[:n]:
            part = mine[i : i + CONTEXT_CHUNKS]
            out.append(
                {
                    "doc": doc,
                    "kind": kind,
                    "chunks": [c.n for c in part],
                    "texts": [c.text for c in part],
                }
            )
    return out


def overlap(a: str, b: str) -> float:
    """Jaccard overlap of the word sets: a rough duplicate detector."""
    x, y = set(rt.tokenize(a)), set(rt.tokenize(b))
    return len(x & y) / len(x | y) if x | y else 0.0


def closest(text: str, questions) -> tuple[str, float]:
    best = max(questions, key=lambda q: overlap(text, q.question))
    return best.id, overlap(text, best.question)


def short(path: str) -> str:
    return path.rsplit("/", 1)[-1]


def label_table(rows: list[dict]) -> str:
    lines = [
        "# Exercise 8: label each synthetic golden",
        "",
        "keep = useful and correct · duplicate = a golden question already covers it "
        "· discard = vague or wrong",
        "",
        "| # | doc | context | question | closest golden | overlap | label |",
        "|---:|---|---|---|---|---:|---|",
    ]
    for i, r in enumerate(rows, 1):
        q = r["input"].replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {i} | {short(r['doc'])} | {r['kind']} | {q} | {r['closest']} "
            f"| {r['overlap']:.2f} | |"
        )
    lines += ["", "## Expected outputs", ""]
    for i, r in enumerate(rows, 1):
        lines.append(f"{i}. {' '.join((r['expected_output'] or '-').split())}")
    return "\n".join(lines) + "\n"


def slug(name: str) -> str:
    """A model name safe for a file name: qwen3.6:35b-a3b -> qwen3.6-35b-a3b."""
    return "".join(ch if ch.isalnum() or ch in ".-" else "-" for ch in name)


def think_value(raw: str | None):
    """CLI text -> Ollama's `think`: None (model default), bool, or a level."""
    if raw is None:
        return None
    low = raw.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("low", "medium", "high"):
        return low
    raise SystemExit(f"--think must be true, false, low, medium or high, not {raw!r}")


class _ThinkClient:
    """Wraps an Ollama client so every chat() call carries `think`.

    DeepEval's OllamaModel builds the chat call itself and has no reasoning
    setting, so this is the smallest way to pass one.
    """

    def __init__(self, client, think):
        self._client, self._think = client, think

    def chat(self, *a, **kw):
        return self._client.chat(*a, think=self._think, **kw)

    def __getattr__(self, name):
        return getattr(self._client, name)


def synth_model(args):
    """(name, DeepEval model, max concurrent calls) for OpenAI or Ollama."""
    if args.ollama:
        from deepeval.models import OllamaModel

        think = think_value(getattr(args, "think", None))

        class ThinkOllama(OllamaModel):
            def load_model(self, async_mode: bool = False):
                client = super().load_model(async_mode)
                return client if think is None else _ThinkClient(client, think)

        model = ThinkOllama(
            model=args.ollama,
            base_url=args.ollama_url,
            temperature=0,
            generation_kwargs={"num_ctx": args.num_ctx},
        )
        name = args.ollama if think is None else f"{args.ollama}-think-{str(think).lower()}"
        return name, model, 1
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set: run lab-openai first")
    from deepeval.models import OpenAIModel

    return args.model, OpenAIModel(model=args.model), 4


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--model", default="gpt-6-luna")
    p.add_argument("--ollama", help="local model, e.g. qwen3.6:35b-a3b")
    p.add_argument("--ollama-url", default="http://localhost:11434")
    p.add_argument("--num-ctx", type=int, default=8192, help="Ollama context window")
    p.add_argument(
        "--think",
        help="Ollama reasoning: true, false, or low/medium/high. Unset = model default",
    )
    args = p.parse_args()

    questions = gs.load()
    chunks = rt.chunk_corpus(rt.load_corpus())
    contexts = pick_contexts(chunks, questions)
    by_doc = {d: [q for q in questions if d in q.relevant_docs] for d in DOCS}

    if args.dry_run:
        for doc, qs in by_doc.items():
            print(f"\n=== {short(doc)}: {len(qs)} golden questions")
            for q in qs:
                print(f"  {q.id} ({q.type}) {q.question}")
        for i, c in enumerate(contexts, 1):
            text = " ".join(" ".join(c["texts"]).split())
            print(f"\n--- context {i} ({c['kind']}) {short(c['doc'])} chunks {c['chunks']}")
            print(f"  {text[:400]}{'...' if len(text) > 400 else ''}")
        n = len(contexts) * PER_CONTEXT
        print(f"\n{len(contexts)} contexts x {PER_CONTEXT} = {n} synthetic goldens.")
        print("Dry run: no API calls. Write your prediction (how many you will keep),")
        print("then run without --dry-run.")
        return

    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    from deepeval.synthesizer import Synthesizer

    model_name, model, concurrent = synth_model(args)
    synth = Synthesizer(model=model, max_concurrent=concurrent, cost_tracking=not args.ollama)
    goldens = synth.generate_goldens_from_contexts(
        contexts=[c["texts"] for c in contexts],
        max_goldens_per_context=PER_CONTEXT,
        source_files=[c["doc"] for c in contexts],
        _send_data=False,
    )

    golden_qs = [q for qs in by_doc.values() for q in qs]
    texts = {tuple(c["texts"]): c for c in contexts}
    rows = []
    for g in goldens:
        ctx = texts.get(tuple(g.context or []), {})
        best, score = closest(g.input, golden_qs)
        rows.append(
            {
                "doc": ctx.get("doc", g.source_file or "?"),
                "kind": ctx.get("kind", "?"),
                "chunks": ctx.get("chunks"),
                "input": g.input,
                "expected_output": g.expected_output,
                "closest": best,
                "overlap": score,
                "metadata": g.additional_metadata,
            }
        )

    RUNS.mkdir(exist_ok=True)
    stamp = f"{dt.datetime.now():%Y%m%d-%H%M%S}"
    out = RUNS / f"ex08-synthetic-{slug(model_name)}-{stamp}.json"
    cost = None if args.ollama else getattr(synth, "synthesis_cost", None)
    out.write_text(
        json.dumps({"model": model_name, "cost_usd": cost, "rows": rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    md = out.with_suffix(".md")
    md.write_text(label_table(rows), encoding="utf-8")

    print(f"\n{len(rows)} synthetic goldens:")
    for i, r in enumerate(rows, 1):
        print(f"{i:2}. [{short(r['doc'])}, {r['kind']}] {r['input']}")
        print(f"    closest golden {r['closest']} (overlap {r['overlap']:.2f})")
    if cost is not None:
        print(f"\nSynthesizer cost: {cost:.4f} USD")
    print(f"Label table: {md.relative_to(P1.parents[1])}")
    print(f"Full results: {out.relative_to(P1.parents[1])}")


if __name__ == "__main__":
    main()
