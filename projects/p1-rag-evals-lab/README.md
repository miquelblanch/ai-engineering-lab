# P1 · RAG Evals Lab

**Question:** does hybrid retrieval (dense + BM25, fused with reciprocal rank fusion) actually beat dense search alone on a real operational corpus, and by how much?

**Status:** measurements finished (2026-12-27), case study pending.

**Short answer:** it depends on the documents. On the public documentation hybrid search wins, [by 0.053 MRR](#final-comparison-2026-12-27), just above the margin set beforehand. On my own notes [it loses by 0.154](#results-2026-12-27-hybrid-search-hurts-on-my-notes) to dense search alone.

## Two corpora, two roles

| | Public corpus | Private corpus |
| --- | --- | --- |
| What | Traefik, Immich and Home Assistant documentation | My own notes vault |
| Where | Downloaded by `fetch_corpus.py`, never committed | Stays on my machine |
| Golden set | Committed here, ~100 questions | Kept local, ~30 questions |
| What gets published | Everything: data source, questions, per-question results | Aggregate metrics only |

The public corpus makes every number reproducible. The private one checks that the conclusion holds on the system I actually run. If hybrid wins on both, the result is solid; if it wins on only one, that is a finding in itself.

Both are operational documentation full of exact identifiers (`forwardAuth`, `immich_postgres`, `binary_sensor`), which is where dense retrieval is expected to struggle.

## Public corpus

```bash
uv run python projects/p1-rag-evals-lab/fetch_corpus.py
```

| Source | Documents | License |
| --- | ---: | --- |
| Traefik (`docs/content`) | 174 | MIT |
| Immich (`docs/docs`) | 87 | AGPL-3.0 |
| Home Assistant (`source/_docs` + 15 integrations) | 103 | CC BY-NC-SA 4.0 |
| **Total** | **364** | |

Each source is pinned to a commit in [`corpus/sources.toml`](corpus/sources.toml). The script writes `data/corpus/manifest.json` with a sha256 per file, so two runs, or two people, can confirm they have the same corpus. The documents keep their original licenses and are not redistributed by this repo.

## Private corpus

[`eval_vault.py`](eval_vault.py) runs the same three retrievers on my notes. Everything runs on my machine, and only averages and counts get published: notes, questions and per-question results stay in `data/private/`, which is gitignored.

```bash
uv run --group p1 python projects/p1-rag-evals-lab/eval_vault.py --vault "$PRIVATE_CORPUS_DIR" --propose
uv run --group p1 python projects/p1-rag-evals-lab/eval_vault.py --vault "$PRIVATE_CORPUS_DIR"
```

**Rule, fixed 2026-12-27 before any question was written:** hybrid search helps on my notes if its MRR is at least 0.05 above the best single retriever, and hurts if it is 0.05 or more below. In between there is no clear winner. The right notes are marked without showing which method found each one.

**Questions proposed by a local model, reviewed by me** ([`vault_propose.py`](vault_propose.py)). `muse-glimmer-1.5:30b` writes each one from a random note and suggests which notes answer it; I accept, edit or discard. This replaces writing them all by hand, decided 2026-12-24 for the plain-words half. The bias: a question written from a note tends to copy its words, which favours keyword search. The model must avoid them in the plain-words half and rewrites when it does not, and the overlap that remains is reported with the results. Rewording can also tilt the test the other way, towards dense search.

### Results (2026-12-27): hybrid search hurts on my notes

566 notes, 2,590 chunks, 30 questions, `bge-m3` on the Mac Mini. My prediction, made before measuring: hybrid wins. It was wrong.

| System | MRR (identifier) | MRR (semantic) | MRR (all) | recall@5 (all) |
|---|---:|---:|---:|---:|
| BM25 | 0.900 | 0.197 | 0.548 | 0.594 |
| **Dense** | **1.000** | **0.700** | **0.850** | **0.928** |
| RRF | 0.947 | 0.445 | 0.696 | 0.763 |

- **By the rule, hybrid hurts:** 0.154 MRR below dense search alone. Against dense it does better in 3 questions, worse in 10 and the same in 17.
- **Why it drops:** in 8 of those 10 questions BM25 does not have the right note in its top 20. RRF rewards notes that appear in both lists, so a note dense search ranks first can end up below others that both methods found. This is hypothesis 4 at work. Nine of the 10 are plain-words questions.

**Limits, two of them made by the test itself:**

- **The plain-words questions were written to avoid the words of the note.** That penalises BM25 and drags RRF down with it. Only 24% of their words appear in the right notes, against 71% for identifier questions. How much of the drop comes from this is not measured.
- **All questions are in Spanish, and 7 of the 30 come from notes in English.** BM25 misses the right note in 4 of those 7. Leaving them out, hybrid is still 0.113 below dense search, so this does not explain the result.
- **I reviewed the questions, not the labels in depth.** I read each proposal, judged whether it made sense and discarded 22. The notes marked as correct are the ones the local model suggested, accepted without changes or a thorough check, so its mistakes, if any, are in the labels.
- **30 questions, one vault.** The result says that hybrid does not always help, not that it always hurts on personal notes.

Since the same day, keyword search drops accents before splitting words. Until then it cut `contraseña` into `contrase` and `a`. The [final comparison](#final-comparison-2026-12-27) on the public corpus includes this change.

## Hypothesis (written 2026-11-23, before any run)

Written before running anything, so the results can prove me wrong.

1. **Identifier questions (48):** BM25 > RRF > dense. Dense will miss more than expected. *I think: true.*
2. **Semantic questions (52):** dense > RRF > BM25, with a smaller gap than in (1). *I think: true.*
3. **All questions:** RRF wins or ties with the best, because it is never the worst in any group. Its value is less about winning than about not losing. *I think: probably true.*
4. **Risk:** when one retriever is much worse than the other in a group, RRF can end up *below* the best one. Fusing with a bad retriever also subtracts. *I think: false.*

## Retrieval harness

`bge-m3` is the embedding model (~1.2 GB).

```bash
ollama pull bge-m3
uv sync --group p1
uv run python projects/p1-rag-evals-lab/eval_retrieval.py
```

| File | What it does |
| --- | --- |
| [`retrieval.py`](retrieval.py) | Chunking (headings outside code blocks, 300-word windows, 50 overlap), BM25 written out, dense cosine over bge-m3 via Ollama, RRF (k=60) |
| [`eval_retrieval.py`](eval_retrieval.py) | recall@5, MRR and nDCG@10 per system, split by identifier / semantic; counts questions where RRF puts the first relevant document lower than the best single retriever (hypothesis 4) |

Every metric is at document level: a document scores as its best chunk, and each retriever hands its top 20 documents to RRF. The first run embeds ~4,900 chunks once and caches them in `data/cache/` (gitignored). The summary prints as a Markdown table; per-question results go to `runs/`.

> **Every number before the section "Cutting documents only at real headings" was measured with the cut used until 2026-12-27**, which took `#` comments in code blocks for headings. The [new cut](#cutting-documents-only-at-real-headings) moves them little: RRF goes from 0.818 to 0.808 MRR and from 0.938 to 0.943 recall@5. The numbers to quote are those of the [final comparison](#final-comparison-2026-12-27). To reproduce the old ones, check out commit `8642985`.

## Results: first run (2026-11-23)

Public corpus (364 documents, 4,933 chunks), 100 questions, bge-m3 on a Mac Mini M4 Pro. Mean over questions; 1.0 is perfect.

| System | recall@5 (id) | MRR (id) | nDCG@10 (id) | recall@5 (sem) | MRR (sem) | nDCG@10 (sem) | recall@5 (all) | MRR (all) | nDCG@10 (all) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 0.889 | 0.804 | 0.825 | 0.731 | 0.562 | 0.627 | 0.807 | 0.679 | 0.722 |
| Dense | 0.955 | 0.781 | 0.817 | 0.885 | 0.711 | 0.778 | 0.918 | 0.745 | 0.797 |
| **RRF** | **0.955** | **0.895** | **0.912** | **0.923** | **0.748** | **0.793** | **0.938** | **0.818** | **0.850** |

RRF ranks the first relevant document lower than the best single retriever for that question in 13 of 100 questions (5 identifier, 8 semantic).

**Against the hypothesis:**

1. Identifier: partly wrong. BM25 beats dense on MRR only narrowly (0.804 vs 0.781), and dense finds the document in the top 5 more often.
2. Semantic: partly wrong. Dense beats BM25, but the gap is *larger* than on identifier questions, not smaller.
3. RRF wins or ties: right, and it wins every group on every metric except a tie on identifier recall@5.
4. RRF below the best: false on average, true for 13 individual questions.

**My conclusion:** sometimes keyword search is clearly right, sometimes semantic search is, and they fail on different questions. Hybrid search wins for these three corpora (Traefik, Immich, Home Assistant).

**Caveat:** Claude wrote the golden set from the documents themselves, so absolute scores are probably inflated. The comparison between systems is fair: all three took the same test.

## Reranker hypothesis (written 2026-11-26, before any run)

Second experiment: Claude reorders the top 20 documents from RRF (one call per question, listwise). Baseline is the first run: RRF MRR 0.818, 13 questions where RRF ranks the first relevant document below the best single retriever ("weak questions").

1. **H1:** MRR (all questions) goes from 0.818 to **≥ 0.88**. *I think: true.*
2. **H2:** at least **7 of the 13** weak questions move their first relevant document up. *I think: true.*
3. **H3:** **no** question that RRF had at position 1 moves down. *I think: true.*
4. **H4:** cost **< 0.50 €** per question (mean) and latency **< 3 s** per question (p95). *I think: true.*

A local cross-encoder is left for another round: without it, H4 has no baseline to compare against, only a budget.

## LLM reranker

Put the API key in `.env` at the repo root (gitignored) or export it in the shell: `ANTHROPIC_API_KEY` for Claude models, `OPENAI_API_KEY` for `gpt-6-luna`. The blocks below have no comments, so they paste cleanly into zsh.

`--estimate` is free (it only counts tokens), `--limit 5` is a smoke test for a few cents, and the last command is the full run that prints H1-H4:

```bash
uv sync --group p1
uv run python projects/p1-rag-evals-lab/eval_rerank.py --estimate
uv run python projects/p1-rag-evals-lab/eval_rerank.py --limit 5
uv run python projects/p1-rag-evals-lab/eval_rerank.py
```

Same experiment with OpenAI (Responses API):

```bash
uv run python projects/p1-rag-evals-lab/eval_rerank.py --model gpt-6-luna --estimate
uv run python projects/p1-rag-evals-lab/eval_rerank.py --model gpt-6-luna
```

| File | What it does |
| --- | --- |
| [`rerank.py`](rerank.py) | One passage per candidate (its best chunk), the prompt, a repair step for the model's answer, and the reranker: one Messages API call per question, structured JSON output, answers cached in `data/cache/rerank.jsonl` |
| [`eval_rerank.py`](eval_rerank.py) | Rebuilds BM25, dense and RRF exactly as `eval_retrieval.py`, reranks the RRF top 20, and checks H1-H4. Tokens, latency and cost of every call go to `runs/` |

Design choices:

- **Listwise, one call per question.** The model sees the 20 passages together and returns their order. Pointwise scoring (one call per passage) avoids position bias but makes 2,000 calls instead of 100 and hits API rate limits. `--order reversed` shows the passages upside down: comparing it with the normal run measures how much position bias there is.
- **One chunk per document.** The golden set labels documents, but documents can be long. The model reads the chunk that BM25 or dense search ranked highest, which is what a RAG system would pass on. If that chunk is the wrong part of the right document, the reranker can't see it.
- **No temperature.** Current Claude models reject `temperature` (the API returns a 400). Reproducibility comes from the cache instead: a rerun reads the stored answers and gives the same numbers for free. `--no-cache` reruns paid, to see how much the answers vary.
- **Structured output.** A JSON schema forces `{"ranking": [...]}`; repeated or missing numbers are repaired (missing passages keep their RRF position). A refusal, a truncated answer or bad JSON keeps the RRF order and is listed at the end.
- **Default model `claude-opus-5-5`, effort `low`.** `--model claude-haiku-5-5` is ~40x cheaper and a fair second experiment.
- **Two providers, one request.** `gpt-*` models go to OpenAI's Responses API with the same system prompt, the same strict JSON schema, no temperature and the same cache. Only the client changes, so a difference in the results is the model's. `gpt-6-luna` costs $0.10 / $0.50 per million tokens (input / output), like Haiku 5.5; its effort also accepts `none` (no reasoning).

## Two embedding models (hypothesis written 2026-12-25, before any run)

`bge-m3` against `qwen3-embedding:0.6b`: same corpus, chunks, questions and metrics, only the model changes. Both have about 0.6B parameters. Qwen3 asks for an instruction in front of the query, not the documents, so `retrieval.query_prefix` adds it.

- **My prediction:** `bge-m3` wins by a wide margin, because it is more complete and has better benchmarks.
- **What counts as a wide margin:** at least **0.05** MRR for dense search alone, all questions. That is 10 of 100 questions moving from second place to first. Anything smaller is no clear winner.

```bash
ollama pull qwen3-embedding:0.6b
uv run python projects/p1-rag-evals-lab/compare_embeddings.py
```

Caveat: these are Ollama's default downloads, and Qwen's is more compressed (639 MB against 1.2 GB), so this compares the two as I would run them, not at equal precision.

### Results (2026-12-25)

Mac Mini M4 Pro. The `bge-m3` rows match the first run exactly, so nothing else changed.

| Model | Search | MRR (identifier) | MRR (semantic) | MRR (all) | recall@5 (all) |
|---|---|---:|---:|---:|---:|
| bge-m3 | dense | 0.781 | **0.711** | 0.745 | **0.918** |
| qwen3-embedding:0.6b | dense | **0.814** | 0.699 | **0.754** | 0.893 |
| bge-m3 | RRF | 0.895 | **0.748** | **0.818** | **0.938** |
| qwen3-embedding:0.6b | RRF | **0.903** | 0.713 | 0.804 | 0.912 |

- **No clear winner.** In dense search alone Qwen is 0.009 MRR ahead, far below the 0.05 margin.
- **My prediction was wrong:** `bge-m3` does not win by a wide margin.
- **The public benchmark did not carry over either.** Qwen's model card puts it 10 points ahead in retrieval (64.6 against 54.6). On these documents the two tie.
- **A tie on average, not question by question.** With Qwen the first relevant document moves up in 20 questions, down in 18 and stays in 62.
- **`bge-m3` stays the default.** It is slightly ahead in RRF, which is what the search engine uses, but those gaps (0.014 MRR, 0.026 recall@5) are also small. The reason to stay is that nothing here justifies a change, not that `bge-m3` proved better.

## Would I use a private chat?

[`chat_compare.py`](chat_compare.py) puts `gpt-6-luna` next to a local model (`muse-glimmer-1.5:30b`), both at reasoning effort `low`: 10 golden questions with their passages and 4 everyday requests without documents. It measures the wait until the first visible word, the total time and the memory, and then shows the answers in blind pairs for me to choose. No LLM judge, and 14 questions only give a first impression.

```bash
uv run python projects/p1-rag-evals-lab/chat_compare.py --dry-run
uv run python projects/p1-rag-evals-lab/chat_compare.py
uv run python projects/p1-rag-evals-lab/chat_compare.py --vote
```

### Results (2026-12-25)

Mac Mini M4 Pro, 64 GB, Ollama 0.40.25. Limits I set before seeing any number, for the first visible word: up to **3 s** is good, up to **10 s** is usable.

| kind | model | n | first word (s), median | worst | total (s), median | worst |
|---|---|---:|---:|---:|---:|---:|
| chat | gpt-6-luna | 4 | 0.3 | 1.0 | 1.5 | 2.0 |
| chat | muse-glimmer-1.5:30b | 4 | 2.2 | 5.0 | 6.3 | 12.6 |
| rag | gpt-6-luna | 10 | 0.4 | 2.5 | 1.0 | 3.2 |
| rag | muse-glimmer-1.5:30b | 10 | **29.0** | 41.2 | 30.4 | 43.3 |

The local model takes 22.7 GB and 23.2 s to load after a pause. All the API answers together cost $0.0043.

Blind votes:

| kind | API better | local better | both fine | neither |
|---|---:|---:|---:|---:|
| chat | 1 | 2 | 1 | 0 |
| rag | 3 | 4 | 2 | 1 |

- **Chat without documents: fast enough.** The median is inside the 3 s limit and the worst case inside 10 s, once the model is loaded.
- **Chat over documents: too slow with this setup.** The wait is reading, not writing: 26.3 s of the 29.0 s median go into reading up to 15 passages. Passing fewer passages should help; not tested.
- **Quality: no visible gap, and no winner either.** 6 votes to 4 with 14 questions is compatible with chance.

What the votes do not say: I can't judge whether the answers about Traefik, Immich or Home Assistant are technically correct, so the 10 rag votes measure how close each answer is to the reference answer, a criterion I settled just before voting. Only the 4 chat votes are plain preference. One voter, one run per question.

## Can I trust the judge?

[`label_answers.py`](label_answers.py) collected 20 labels before any judge scored those answers for correctness, and [`calibrate_judge.py`](calibrate_judge.py) compares a judge with them. The question is only whether the answer says everything the reference says without contradicting it. I marked 12 ok and 8 wrong, so a judge that passed everything unread would agree on 12 of 20, with kappa 0.

| judge | agreement | kappa | too soft | too harsh | cost |
|---|---:|---:|---|---|---:|
| gpt-6-luna (2026-12-25) | 15/20 | 0.44 | q025 q048 q059 q079 | q024 | $0.0020 |

- **My prediction was wrong:** I expected 20 of 20.
- **Agreement does not say who is right.** Reading the five disagreements against the rule, the judge looks right in q024, q025, q059 and q079, and my label in q048. So part of the gap is noise in my own labels.
- **q048 is the exercise 5 problem again:** the judge's reason names the missing fact, but the score is 0.80 and 0.80 passes.
- **The labels stay as they were.** Correcting them after reading the judge would inflate the agreement, and only the disagreements have been reviewed: an answer we both got wrong would not show up.

**Do I agree with myself?** A day later I labelled the same 20 answers again, in another order and without seeing the first labels: 15 of 20 match, or 12 of 15 counting only the answers whose judge score I had not seen. All five changes go from wrong to ok. So my labels are not firm enough yet to rank judges, and [`settle_labels.py`](settle_labels.py) goes through the five again one fact at a time. Second round: [`judge_labels_round2.json`](judge_labels_round2.json).

**All 20 settled fact by fact** ([`judge_labels_settled.json`](judge_labels_settled.json)): 16 ok, 1 wrong, 3 unsure. The same judge scores, against each set of labels:

| my labels | ok / wrong / unsure | agreement | kappa | passing everything would give |
|---|---|---:|---:|---:|
| first round | 12 / 8 / 0 | 15/20 | 0.44 | 12/20 |
| second round | 17 / 3 / 0 | 14/20 | 0.08 | 17/20 |
| fact by fact | 16 / 1 / 3 | 15/17 | 0.45 | 16/17 |

- **These labels can't tell whether the judge catches errors.** Only one answer is wrong, so passing everything unread would beat the judge.
- **Going fact by fact did not remove every labelling mistake.** In q024 I marked the 5 s timeout as present, and the answer says it does not know it. The label stays as given.

**A limit of these labels:** what I find hard is the technical content, not the rule. Comparing with a reference avoids judging whether an answer is true, but I still have to recognise the same fact in other words. "Unsure" answers are left out of the comparison and counted apart. They are probably the harder ones, so the result will only speak for the answers I could judge.

### Planted errors

[`planted_errors.py`](planted_errors.py) takes the labeller out. For 17 questions it holds an intact answer, one with a fact removed and one with a fact changed, so the truth is known by construction. My prediction: it catches 9 out of 10 damaged answers.

| gpt-6-luna, 2026-12-26 | should | right | average score | lowest | highest |
|---|---|---:|---:|---:|---:|
| intact | pass | 17/17 | 1.00 | 1.00 | 1.00 |
| missing a fact | fail | 14/17 | 0.67 | 0.50 | 0.80 |
| changed fact | fail | 17/17 | 0.12 | 0.00 | 0.20 |

- **It catches 31 of 34, as predicted, with no false alarms.** Cost: $0.0047.
- **The three it misses are omissions scored exactly 0.80**, the pass mark. In all three the judge's reason names the missing fact: it sees the error and passes it anyway.
- **Limits:** the answers are hand-written, tidier than real ones, with a single error each. One run.

**A stricter pass mark, checked on new questions.** Those omissions suggested failing an answer at 0.80, so the pass mark had to be tested on other questions: 80 answers to 20 of them ([`planted_confirm.py`](planted_confirm.py)), now with a fourth kind, correct but padded with extra text. The rule was fixed first: 0.9 replaces 0.8 only if it catches at least 36 of 40 errors and passes at least 38 of 40 good answers. My prediction: 38 and 38.

| gpt-6-luna, 2026-12-26 | errors caught | good answers passed |
|---|---:|---:|
| pass mark 0.8 | 32/40 | 40/40 |
| pass mark 0.9 | 40/40 | 40/40 |

- **The pass mark is now 0.9.** No omission scored above 0.80 and no good answer below 1.00. Cost: $0.0074.
- **On the 17 real answers with a settled label, 0.9 agrees in 14 and 0.8 in 15.** The extra disagreement is q048, where the judge names a missing fact. Those labels are too noisy and one-sided to overrule the planted test.
- **The exam is too easy to rank good judges.** With 80 of 80, no model can score higher, so it can only show that a cheaper or a local judge is good enough. It does not show that Luna is the best judge, nor that it is right 100% of the time on real answers.

**Is a local judge good enough? Yes.** [`judges.py`](judges.py) holds the candidates and the rule to choose between them, both fixed before the first of them took the exam. After Luna's result a dearer model can't be chosen, so Terra, Sonnet, Gemini and DeepSeek (`deepseek-flash`, $0.15 / $0.60 off-peak) are not worth running. The local model costs nothing per answer, and the private vault needs a local judge anyway. It runs with `--think low`, set before its exam.

| pass mark 0.9, 2026-12-26 | errors caught | good answers passed | caught at 0.8 | s per answer, median (worst) | cost |
|---|---:|---:|---:|---:|---:|
| gpt-6-luna | 40/40 | 40/40 | 32/40 | not recorded | $0.0074 |
| muse-glimmer-1.5:30b, `--think low`, Mac Mini | 40/40 | 40/40 | 38/40 | 4.3 (29.8) | $0 |

- **The rule picks the local model:** same result, lower price. My prediction was 37 and 38.
- **Not tested yet:** the local judge has not scored the real labelled answers, nor anything from the vault. One run each.

Raw labels and scores: [`judge_labels.json`](judge_labels.json). One run, 20 answers: a rough estimate.

## What happens inside one question

[`trace_question.py`](trace_question.py) runs one question and records its steps in a Langfuse running on the Mac Mini: **search** (passages found), **answer** (prompt, text, tokens and cost) and **judge** (the correctness score). The score says that something failed; the trace helps to see at which step.

- **My prediction (2026-12-26, before any trace):** answering takes longest.
- Loading the local models and preparing the indexes stay out of the trace, and the answer cache is not used, so the times are real.

```bash
uv run --group p1 python projects/p1-rag-evals-lab/trace_question.py --dry-run
uv run --group p1 python projects/p1-rag-evals-lab/trace_question.py --ids q083
```

### First traces (2026-12-26)

q083, Mac Mini M4 Pro, one run each:

| step | without judge | with judge |
|---|---:|---:|
| search | 0.07 s | 0.07 s |
| answer (`gpt-6-luna`) | 2.72 s | 2.59 s |
| judge (`muse-glimmer-1.5:30b`) | - | **7.91 s** |
| cost | $0.00041 | $0.00041 |
| score | - | 1.00 (pass) |

- **My prediction holds only without the judge.** Answering is 97% of what a user waits for, but judging takes three times as long. The judge runs after the answer, so in real use it would not add to the wait.
- **The citation is right.** I opened the trace and found the `state_class` instructions in passage [2]. This is the document that failed when only its introduction reached the model.
- **Memory is tight.** Langfuse uses 1.6 GiB in total and the judge 18 GiB. Together they fit with normal memory pressure, but without room for another large model.
- **Limits:** one question, one run. It shows how a trace is read, not how long a typical question takes.

**Finding a failure: q008.** The answer was "I don't know" and the judge gave it 0.00. My prediction: search failed. The trace confirms it. Search found the right document, `inflightreq.md`, but handed over its introduction and two configuration examples. The passage with the fact (`HTTP 429`) never reached the model, so its "I don't know" was the right thing to say.

**How many chunks would it take?** My fix would be to pass more chunks per document, and my prediction was 5 at most. [`chunks_needed.py`](chunks_needed.py) puts the `HTTP 429` passage in exactly fifth place, with 3 passed now. One question is not a reason to change the default, so the rule for 5 against 3 is written in that file before measuring the other questions.

| chunks per document | evidence arrives, 80 holdout questions | words read per question |
|---:|---:|---:|
| 1 | 42 | 667 |
| 3 (now) | 67 | 1,999 |
| 5 | 73 | 3,114 |
| 10 | 76 | 5,332 |

My prediction was 90% with 5 chunks, and it is 73 of 80 (91%). That is 6 more than with 3, above the 4 the rule asks for, so the change earns a paid test with real answers: [`compare_chunks.py`](compare_chunks.py). Those 80 questions had been used once before, to confirm 3 chunks against 1, but none of them suggested trying 5.

**With real answers, 3 chunks stay.** `gpt-6-luna` answered the 80 questions with each setting and the local judge scored them (2026-12-26):

| chunks per document | answers that pass | cost per 1,000 answers |
|---:|---:|---:|
| 3 | 65/80 | $0.42 |
| 5 | 67/80 | $0.64 |

- **Net gain +2, and the rule asked for 4.** Three questions pass only with 5 (q033, q057, q082) and one only with 3 (q011). A gap this small can be chance, for 52% more cost.
- **My prediction was 90% with 5 chunks, and it is 84%.** The evidence arrives in 73 questions, but only 67 answers pass: getting the fact to the model is not enough.
- **q008 still fails.** The rule decides for the whole set, not for the question that started this.
- **Next suspect: how documents are cut.** `retrieval.chunk` treats `#` comments inside code blocks as headings: 524 of the 4,247 cuts, in 105 of the 364 documents. That is where the near-empty configuration chunks of q008 come from. Fixed in the next section.
- **Limits:** one run per question, and the judge can be wrong too.

## Cutting documents only at real headings

[`compare_chunking.py`](compare_chunking.py) compares the old cut with one that ignores `#` inside code blocks. The rule was written before measuring: this corrects an error, so it only has to not lose, first in evidence that arrives and then in answers that pass. Both checks use the 80 holdout questions and 3 chunks per document (2026-12-27).

| | old cut | new cut | my prediction |
|---|---:|---:|---:|
| chunks | 4,933 | 4,422 | |
| chunks under 20 words | 788 | 458 | |
| evidence arrives | 67/80 | 67/80 | 75 |
| answers that pass | 65/80 | 66/80 | 65 |
| MRR, RRF, all 100 | 0.818 | 0.808 | |
| recall@5, RRF, all 100 | 0.938 | 0.943 | |

- **The new cut stays, but it does not search better.** It passes the rule with a tie and a +1 that can be chance. It is the default because it is correct and costs nothing measurable.
- **Why nothing improves:** in 75 of the 80 questions the chunk that holds the answer is word for word the same. The old cut broke configuration examples, and the answers are mostly in the text and the option tables.
- **The three answers that change show how noisy one run is.** q036 and q082 pass now because the answer adds a detail it left out before. In q074 the wording changes and the score drops from 1.00 to 0.80.
- **q008 still fails:** the `HTTP 429` passage does not arrive with either cut.
- **Where the other failures are:** 12 questions miss the evidence with both cuts. In 4 the right document is not in the top 5. In 7 it is, but other chunks of it are chosen. In q016 the saved data does not say which.
- **Limits:** one run per question, and 20 of the 80 got exactly the same passages, so only 60 answers were really compared. BM25 alone goes from 0.679 to 0.673 MRR; dense alone is measured in the next section. The reranker has not been measured again.

## Final comparison (2026-12-27)

The same 100 public questions with the search engine as it stays: documents cut only at real headings (4,422 chunks) and accents dropped in keyword search. Same rule as for the vault, fixed before this run: hybrid wins if its MRR is at least 0.05 above the best single retriever.

| System | MRR (identifier) | MRR (semantic) | MRR (all) | recall@5 (all) | nDCG@10 (all) |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.797 | 0.560 | 0.673 | 0.797 | 0.715 |
| Dense | 0.791 | 0.721 | 0.755 | 0.918 | 0.805 |
| **RRF** | **0.885** | **0.736** | **0.808** | **0.943** | **0.846** |

- **Hybrid wins by the rule, narrowly:** 0.053 above dense search, with the bar at 0.05. In the first run the gap was 0.073.
- **My prediction was wrong:** I expected keyword search to win on manuals. It comes last overall, and practically ties with dense search on identifier questions.
- **The gain is in the identifier questions:** 0.094 above dense there, against 0.016 in plain-words questions.
- **Question by question against dense:** better in 24, worse in 14, the same in 62.
- **Limit:** with 100 questions a gap this size is not certain. Resampling them gives a 95% interval from -0.008 to 0.114, which includes zero.
- **The reranker is not comparable with this table.** Its 0.818 to 0.925 MRR was measured with the old cut, on both sides, and has not been repeated.

## Decisions

- **Documents are cut only at real headings** (decided 2026-12-27, by the rule in [`compare_chunking.py`](compare_chunking.py)): 67 against 67 in evidence and 66 against 65 in answers.
- **3 chunks per document confirmed against 5** (decided 2026-12-26, by the rule in [`chunks_needed.py`](chunks_needed.py)): 65 against 67 of 80, short of the 4 extra passes it asked for.
- **Correctness judge: `muse-glimmer-1.5:30b` with `--think low`, pass mark 0.9** (decided 2026-12-26, by the rule in [`judges.py`](judges.py)). It ties with `gpt-6-luna` on the planted errors, costs nothing per answer and sends nothing outside the machine. Exercises already run keep the judge and the 0.8 pass mark they used.
- **Faithfulness judge: G-Eval, not `FaithfulnessMetric`** (decided 2026-12-24). In [exercise 6](exercises/ex06_faithfulness.py) two lies were planted in correct answers. The built-in metric scored the invented option in q022 1.00: it only flags claims the context contradicts, and a claim the context does not mention counts as "idk" and passes (`penalize_ambiguous_claims=False` by default). The G-Eval with the steps in `ex06_faithfulness.STEPS` scored both lies low (0.10 and 0.40) with no false alarms on the honest answers. It is also the default of [exercise 7](exercises/ex07_dataset.py) (`--faithfulness builtin` keeps the other for comparison).
- **3 chunks per document** passed to the generator (`answer.CHUNKS_PER_DOC`), after the check on the 80 holdout questions in exercise 7.
- **Private-vault questions: mixed** (decided 2026-12-24, [exercise 8](exercises/ex08_synthetic.py)). Identifier questions come from DeepEval's `Synthesizer` on a local model and are filtered by hand; semantic questions are written by hand. In the test 4 of 10 synthetic questions were usable, and none read like a user describing a problem.

## Plan

- ~~A hand-labelled golden set~~ Done: [100 questions](golden/README.md), 48 built around exact identifiers and 52 in plain language, each with its source document and a verbatim quote.
- An eval harness with pytest + DeepEval: recall@5, MRR, nDCG@10 and faithfulness.
  Practice first: [one exercise per section of the DeepEval course](exercises/deepeval-course.md).
- ~~Two LLM judges calibrated against 30 of my own labels~~ Done with `gpt-6-luna` and a local model instead of Claude, and with planted errors, because my labels were not firm enough.
  10 labels done in exercise 5; the other 20 ([`judge_labels.json`](judge_labels.json)) come from [`label_answers.py`](label_answers.py), blind to any judge. [`calibrate_judge.py`](calibrate_judge.py) compares a judge with them. They measure agreement with the reference answer, not technical truth.
- Comparisons: ~~dense vs BM25 vs RRF vs reranker~~, chunk sizes, ~~two embedding models~~ (done).
- ~~Traces in Langfuse~~ First ones done, [one question at a time](#what-happens-inside-one-question).

**Case study:** *Does hybrid retrieval actually help?*
