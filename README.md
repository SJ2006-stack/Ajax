# Ajax

Ajax is a local **evaluation harness** for enterprise RAG systems. It runs a system under test against bundled fixtures or public enterprise benchmarks, writes predictions, and scores them with a **deterministic local verifier**. Official leaderboard judges are optional and separate from that local score.

The default system under test is the six-layer `enterpriserag` pipeline (ingest, plan, retrieve, expand, adjudicate, generate/abstain). Any other system can be scored if it writes the same answers file.

Historical scored runs live in [`benchmark.md`](benchmark.md) and [`benchmark-runs.jsonl`](benchmark-runs.jsonl). Those files are the recorded measurements. This README does not add new numbers.

## What it measures

The local verifier in `src/enterpriserag/score.py` does not call an LLM. Given gold questions and a predictions file, it always returns the same metrics.

**EnterpriseRAG-Bench (ERB)** predictions are JSONL rows with `question_id`, `answer`, and `document_ids`. For each scored question the verifier computes:

| Metric | Rule |
| --- | --- |
| Document recall / precision | Overlap between `expected_doc_ids` and predicted `document_ids` |
| Extra docs | Predicted ids that are not in the gold set |
| Fact completeness | Share of `answer_facts` whose tokens are at least 70% present in the answer |
| Abstention | Exact abstain string, or a small set of "cannot find" / "I don't know" variants |
| Overall (answerable) | `1.0 * completeness` if completeness is at least 0.5, else `0.0` |
| Overall (`info_not_found`) | `1.0` only if the system abstains and cites no documents |

**Salesforce HERB** predictions use the official JSON lists (`question`, `answer`, `ground_truth`, `type`). Local scoring is type-specific:

| HERB type | Local score |
| --- | --- |
| `person` | F1 of `eid_*` ids extracted from the answer vs gold ids |
| `url` / `pr` | F1 of URLs extracted from the answer vs gold URLs |
| `company` | F1 of comma/semicolon/newline split names vs gold names |
| other answerable types | Fact-token completeness against gold strings |
| unanswerable | `1.0` if the answer looks like an abstention, else `0.0` |

The printed report also includes category breakdowns, abstention rate, and mean latency when the predictions file has `latency_ms`. The footer `(local proxy; official LLM judge is --official)` means the number is this verifier, not the upstream LLM judge.

`--official` tries the Onyx ERB judge or Salesforce HERB `evaluate.py`. Those paths need extra downloads and a working judge model. They are not required to get a local score.

## Environments and datasets

| Track | What is in the repo | What a full run needs |
| --- | --- | --- |
| ERB fixture | 4 questions, 5 source documents under `src/enterpriserag/fixtures/corpus/` | Nothing else. This is the quickstart environment. |
| HERB fixture | ActionGenie slice under `src/enterpriserag/fixtures/herb/` (2 answerable + 1 unanswerable) | Nothing else. Use `bench herb --smoke`. |
| ERB official questions | Not vendored | `bench setup` downloads 500 questions and about 722 gold `expected_doc_ids`. The ~512k document dump is not downloaded automatically. |
| HERB 30 products | Not vendored | `bench setup` clones [SalesforceAIResearch/HERB](https://github.com/SalesforceAIResearch/HERB). Filter with `--product`. |

`bench *` forces the in-memory `MemoryGraph`, 64-dim hash embeddings, and a local catalog. It does not open HydraDB even if `HYDRA_AUTH_TOKEN` is set.

Two generators ship with the harness:

- `--model extractive`: no network. The planner uses heuristics. The synthesizer returns retrieved evidence sentences. This is the CI and quickstart baseline.
- default `qwen2.5:3b`: local Ollama at `http://127.0.0.1:11434/v1`. Needs `pip install '.[llm]'` and a running Ollama model.

Optional BGE rerank (`BAAI/bge-reranker-v2-m3`) needs `pip install '.[rerank]'`. Without it, rerank is lexical overlap.

## Quickstart

Python 3.11 or newer. From a fresh clone:

```bash
python3 -m pip install -e ".[dev]"
python3 -m enterpriserag bench quickstart
```

That command:

1. Ingests the bundled 4-question ERB fixture into `.data-quickstart/`
2. Answers with the extractive baseline
3. Scores the answers with the local verifier
4. Prints `overall` and the other local metrics
5. Does **not** append `benchmark-runs.jsonl` or rewrite `benchmark.md`

You should see a line `enterpriserag-bench: 4 questions` and an `overall` value between 0 and 1. The extractive baseline is a harness check, not a leaderboard submission.

Score an existing predictions file without running a model:

```bash
python3 -m enterpriserag bench score path/to/answers.jsonl \
  --benchmark erb \
  --questions src/enterpriserag/fixtures/corpus/questions.jsonl \
  --no-record
```

`./er` is a thin wrapper around `python3 -m enterpriserag`. It prefers a local pyenv 3.12.10 interpreter when that path exists, otherwise `python3`.

## Run the bundled system on a fixture or a public track

Ollama path (optional):

```bash
python3 -m pip install -e ".[llm]"
ollama pull qwen2.5:3b
python3 -m enterpriserag bench erb --smoke --model qwen2.5:3b --no-record
python3 -m enterpriserag bench herb --smoke --model qwen2.5:3b --no-record
```

Public datasets:

```bash
python3 -m enterpriserag bench setup
python3 -m enterpriserag bench erb --limit 2 --no-record
python3 -m enterpriserag bench herb --product ActionGenie --no-record
```

`--smoke` is opt-in. `bench erb` without `--smoke` expects the downloaded gold corpus. `bench herb` without `--smoke` expects the cloned 30-product tree. Missing data is an error, not a silent fallback to the fixture.

`--skip-ingest` reuses `.data-erb` or `.data-herb`. Do not `--skip-ingest` after `--smoke`: those directories are shared, and a smoke ingest overwrites the catalog.

Every `bench erb`, `bench herb`, and `bench score` appends to `benchmark-runs.jsonl` and rewrites the run-history section of `benchmark.md` unless you pass `--no-record`. Use `--note` to tag a recorded run. Override log paths with `ENTERPRISERAG_RUNLOG` and `ENTERPRISERAG_BENCH_REPORT`.

```bash
python3 -m enterpriserag bench history --no-write
```

## Add a new task

**ERB-style task.** Create a corpus directory the ingest layout accepts:

- `questions.jsonl` with one object per line: `question_id`, `question`, `question_type`, `expected_doc_ids`, `answer_facts` (and optional `source_types`, `gold_answer`)
- documents as `generated_data/sources/**/*.json` with `dataset_doc_uuid` / `doc_id`, `title`, and body fields, **or** a `documents.jsonl` of the same records

Then:

```bash
python3 -m enterpriserag ingest --memory --data-dir .data-custom --corpus path/to/corpus --full
python3 -m enterpriserag eval --memory --data-dir .data-custom \
  --questions path/to/corpus/questions.jsonl --out answers.jsonl --model extractive
python3 -m enterpriserag bench score answers.jsonl --benchmark erb \
  --questions path/to/corpus/questions.jsonl --no-record
```

`question_type` values the planner already maps include `basic`, `semantic`, `completeness`, `conflicting_info`, `info_not_found`, `project`, `constrained`, and `high_level`. Unknown types still score; they just miss the alias table in `schema.py`.

**HERB-style task.** Match the Salesforce layout: `data/products/<Product>.json` plus `data/metadata/employee.json` and `customers_data.json`. Product JSON holds documents, Slack, meetings, PRs, `answerable_questions`, and `unanswerable_questions`. Run `eval --questions path/to/data --mode ans` or `--mode unans`, write `--herb-out`, then `bench score herb_ans.json --benchmark herb --no-record`.

## Add a new system

The verifier only needs a predictions file. It does not import your retriever.

1. Read the gold questions for the track.
2. Write ERB `answers.jsonl` (`question_id`, `answer`, `document_ids`, optional `latency_ms`) or HERB eval JSON (`question`, `answer`, `ground_truth`, `type`).
3. Run `bench score` as above.

To swap the generator inside the bundled pipeline, implement `complete(system, user) -> str` and `embed(texts) -> list[list[float]]` (see `LlmClient` in `llm.py`) and pass that client into `run_eval` / `answer_question`. CLI runs currently construct the client through `make_llm()` (`extractive` or Ollama).

Ablations for the bundled pipeline: `--ablation baseline|fusion-only|rerank-expansion-only|citation-only|combined`.

## Layout

| Path | Role |
| --- | --- |
| `src/enterpriserag/` | Harness, pipeline, verifier, fixtures |
| `src/enterpriserag/score.py` | Deterministic local verifier |
| `src/enterpriserag/bench.py` | Dataset download, predict+score loops, quickstart |
| `./er` | Wrapper around `python3 -m enterpriserag` |
| `benchmark.md` | Notes plus recorded run history |
| `benchmark-runs.jsonl` | Append-only scored runs (committed) |
| `tests/` | Unit tests, including the offline quickstart |
| `.github/workflows/ci.yml` | Pytest and `bench quickstart` on Python 3.11 and 3.12 |

## Previously recorded coverage

These figures are copied from the committed run log. They were produced on 20 August 2026 with the models named there. They are not re-measured by the extractive quickstart.

| Track | Status | Local overall | Notes |
| --- | --- | ---: | --- |
| ERB smoke | recorded | 0.625 | `gemma-4-31b-it`. Recall 1.0; completeness missed gold fact strings. |
| ERB 500 | not run | n/a | Gold docs were described as present under `.benches/erb-data/` on the original machine. |
| ERB full 511k | not ingested | n/a | Zip/parquet is not auto-downloaded. |
| HERB smoke | recorded | 0.000 / 1.000 | `qwen2.5:3b`. Answerable abstained; unanswerable is a planner skip. |
| HERB ActionGenie | recorded (canonical) | 0.000 / 1.000 | Ingest then 26 answerable + 16 unanswerable. See `benchmark.md`. |
| HERB ActionGenie `--skip-ingest` | recorded, contaminated | 0.000 / 1.000 | Ran after `--smoke` rewrote the catalog. Not a second clean measurement. |
| HERB `--official` | attempted, failed | local proxy still 0.000 / 1.000 | Judge 404s (`response_format=json` is not a real Ollama chat route). |
| HERB 30 products | ingest recorded; eval was in progress | n/a | See `benchmark.md`. |
| `--bge` rerank | not installed in those runs | n/a | Lexical overlap fallback. |

Canonical HERB run ids: `20260820T092948Z-herb-ActionGenie-ans` and `_unans`.

Apache-2.0. Optional extras: `llm`, `bench`, `vectors`, `rerank`, `tokens`, `dev` (see `pyproject.toml`).
