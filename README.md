# enterpriserag

Six-layer enterprise RAG (ingest → plan → retrieve → expand → adjudicate → generate/abstain) aimed at [EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench) and [Salesforce HERB](https://github.com/SalesforceAIResearch/HERB).

Bench runs use **in-memory `MemoryGraph`**, **64-dim hash embeddings**, and **local Ollama** (`qwen2.5:3b` by default). They do **not** hit HydraDB or a real embedder. Scoring after a run is a **local deterministic proxy**. Leaderboard numbers need the official LLM judges (`--official`), which are not working against Ollama yet.

The living score table is [`benchmark.md`](benchmark.md) (rewritten from `benchmark-runs.jsonl` on every run). This README is the coverage snapshot as of **20 August 2026**.

## Covered till now

| Track | What | Status | Local overall | Notes |
| --- | --- | --- | ---: | --- |
| ERB smoke | 4 fixture questions, 5 docs | **done** | **0.625** | `gemma-4-31b-it`. Recall 1.0; completeness missed gold fact strings. |
| ERB 500 | 500 Q vs 722 gold docs | **not run** | — | Gold docs are on disk under `.benches/erb-data/`. |
| ERB full 511k | published retrieval pool | **not ingested** | — | Zip/parquet is not auto-downloaded. |
| HERB smoke | 2 ans + 1 unans fixture | **done** | **0.000 / 1.000** | `qwen2.5:3b`. Answerable abstained; unans is a planner skip. |
| HERB ActionGenie | 26 ans + 16 unans, 1262 docs | **done** (canonical) | **0.000 / 1.000** | Ingest+eval, sequential, ~17s/Q. See below. |
| HERB ActionGenie `--skip-ingest` | same 26+16, reused `.data-herb` | **done, contaminated** | 0.000 / 1.000 | Ran after `--smoke` rewrote the catalog. Do not treat as a second measurement. |
| HERB `--official` | Salesforce `evaluate.py` via Ollama | **attempted, failed** | local proxy still 0.000 / 1.000 | Judge 404s (`response_format=json` is not a real Ollama chat route). |
| HERB 30 products | ~815 ans + ~699 unans, 38,602 docs | **ingest done; eval in progress** | — | Started after the paste of `./er bench herb` with no `--product`. ~150s/Q on the first items. |
| `--bge` rerank | `BAAI/bge-reranker-v2-m3` | **not installed** | — | Lexical overlap fallback every run. |

**Canonical HERB number** is run `20260820T092948Z-herb-ActionGenie-ans` / `_unans`: ingest people=650, documents=1262, then 26+16 questions. Everything after `--smoke` shares `.data-herb` and is not a clean re-measure.

### ActionGenie answerable (26) — why 0.000

- Abstention **88.5%** (23/26). Company, content, and PR abstained 100%. Person abstained 75%.
- Three `person` questions (0001, 0002, 0004) did answer and still scored 0: local F1 looks for `eid_*` in the text; the synthesizer emits prose.
- Gold citations average **90** per question (min 17, max 299). Q23–Q26 have 299 each.
- Layer 6 only answers if confidence ≥ 0.75, and generation only feeds **5 evidence chunks**. Employee IDs live in `herb_employee_directory`; if that doc is not in those 5, the model never sees an `eid_`.
- Unanswerable **1.000 in ~1ms** is not retrieval quality. Those questions are labeled `info_not_found` and skip retrieve on purpose.

### Also happened, not a score

- Gemini `gemma-4-26b` / `gemma-4-31b` free-tier **429s** (16k input tokens/min) then timeouts. Cloud Gemini is disabled in `make_llm()`; benches stay on Ollama.
- Pasting a comment block of seven `./er bench herb …` commands into zsh ran them as a chain. `--smoke` clobbered `.data-herb`, then `--skip-ingest` and `--official` and the full 30-product ingest reused or overwrote that tree.
- `erb-answers.jsonl.score.json` on disk (2 questions, overall 0.25) is **not** in `benchmark-runs.jsonl`. Trust the run log, not leftover prediction files.

## Setup

Homebrew `python3` on this machine is 3.14 and does not have this package. Use pyenv **3.12.10** via `./er`.

```bash
cd enterpriserag
chmod +x ./er          # once
ollama run qwen2.5:3b  # keep this up
./er bench setup       # clone HERB + fetch ERB questions and 722 gold docs
```

## Commands that are safe to run next

One command at a time. Do **not** paste a list.

```bash
# coverage snapshot
./er bench history --no-write

# only after killing the 30-product eval, if you still want ActionGenie
./er bench herb --product ActionGenie --mode ans --note "clean ActionGenie re-ingest"
```

Avoid until ActionGenie answerable is non-zero:

- `./er bench herb` with no `--product` (all 30 products, ~1,514 questions)
- `--official` (Ollama 404)
- `--skip-ingest` after `--smoke` (same `.data-herb`)
- `./er bench erb` (500 questions) unless you mean to start that track

## Layout

| Path | Role |
| --- | --- |
| `src/enterpriserag/` | Package |
| `./er` | Wrapper: pyenv 3.12.10 + `PYTHONPATH=src` |
| `benchmark.md` | Full harness notes + auto-generated run history |
| `benchmark-runs.jsonl` | Append-only scored runs (committed) |
| `.benches/` | HERB clone + ERB questions/gold docs |
| `.data-erb` / `.data-herb` | Bench graphs (MemoryGraph + SQLite). **Shared** across smoke and product runs. |

Apache-2.0. Optional extras: `llm`, `bench`, `vectors`, `rerank` (see `pyproject.toml`).
