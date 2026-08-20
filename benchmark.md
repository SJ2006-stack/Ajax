# enterpriserag benchmark report

**Date:** 20 August 2026  
**Package:** `enterpriserag` 0.1.0  
**What this measures:** the six-layer HydraDB RAG pipeline on two public enterprise RAG benchmarks, plus tiny bundled fixtures used to smoke-test the harness.

There is no hosted eval API. “Online” here means downloading datasets from GitHub / HuggingFace. Scoring after a run is a **local deterministic proxy**. Leaderboard numbers still require the official LLM judges (`--official`).

**Covered till now (20 Aug 2026):** ERB smoke **0.625**; HERB ActionGenie ans **0.000** / unans **1.000**; HERB `--official` 404’d on Ollama; 30-product ingest finished and eval is running. Full checklist: [`README.md`](README.md) and §6. Do not edit the Run history table by hand.

---

## 1. What we are scoring

The system under test is the `enterpriserag` query path, not a raw retriever:

| Layer | Module | What it does in a bench run |
| --- | --- | --- |
| 0 Ingest | `ingest/writer.py`, `ingest/herb.py` | People, projects, documents, chunks, facts, relationships into a graph + SQLite catalog |
| 1 Plan | `plan.py` | Intent, entities, keywords (LLM JSON plan, with heuristics as fallback) |
| 2 Retrieve | `retrieve.py` | Local BM25 + 64-dim hash dense search, lexical or optional BGE rerank |
| 3 Expand | `retrieve.py` | Graph paths, `maxLen=2`, cap 50 |
| 4 Adjudicate | `adjudicate.py` | Conflict resolution by source authority + timestamp |
| 5 Generate | `generate.py` | Sentence evidence from the top **5** chunks, then a local Ollama synthesizer (prose + square-bracket citations). Not a Gemini call in `bench *`. |
| 6 Abstain | `gate.py` | Answer only if confidence ≥ **0.75** and citation validation passes (`ablation=combined`); otherwise the fixed abstain string |

**Runtime used by `bench *` (forced, even if `HYDRA_AUTH_TOKEN` is set):**

- Graph: in-memory `MemoryGraph` (not Bolt/HydraDB)
- Data dirs: `.data-erb` / `.data-herb` instead of `.data`
- Embeddings: `HashEmbedder` (64-dim bag-of-hash, not a real embedding model)
- LLM: local Ollama OpenAI-compatible API at `http://127.0.0.1:11434/v1`
  - Default model: `qwen2.5:3b` (`OLLAMA_MODEL` and `OLLAMA_BASE_URL` override it)
  - `temperature=0`, `max_tokens=600`, timeout 300s, no retries
  - Ollama options: `num_thread=4`, `num_ctx=4096`, `keep_alive=-1`
  - Cloud Gemini code remains available in `llm.py` but is disabled in `make_llm()`
- Evaluation concurrency / question batch: 1 worker by default, so questions run
  sequentially (`ENTERPRISERAG_WORKERS` can override it)
- Optional: `--bge` loads `BAAI/bge-reranker-v2-m3` if `sentence-transformers` is installed; otherwise lexical overlap rerank

Abstain string (must match for local `info_not_found` / HERB unanswerable credit):

> I cannot find a reliable, verifiable answer to this query in the provided corpora.

Source authority used when two facts conflict (higher wins):

| Source | Rank |
| --- | ---: |
| confluence | 90 |
| jira | 80 |
| linear | 70 |
| github | 60 |
| url | 55 |
| google_drive | 50 |
| fireflies | 40 |
| hubspot | 30 |
| gmail | 20 |
| slack | 10 |
| anything else | 1 |

---

## 2. Two official tracks

| Track | Upstream | Official scale | What this repo actually ingests by default |
| --- | --- | --- | --- |
| **ERB** | [onyx-dot-app/EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench) (HuggingFace `onyx-dot-app/EnterpriseRAG-Bench`) | **500 questions**, **~511,962 documents** (~1.17GB zip / 1.41GB parquet) | **500 questions** vs **722 gold `expected_doc_ids`** (~7.1MB). The 500k-doc dump is **not** auto-downloaded. |
| **HERB** | [SalesforceAIResearch/HERB](https://github.com/SalesforceAIResearch/HERB) (paper [2506.23139](https://arxiv.org/abs/2506.23139), HF `Salesforce/HERB`) | **30 products**, **~815 answerable + ~699 unanswerable**, paper retrieval pool **39,190** artifacts | Local clone at `.benches/herb-repo/data`. Full product JSON is ingested (`full=True`). Filter with `--product`. |

`extra_questions.jsonl` (100 metadata questions) is downloaded with ERB setup but **is not part of `bench erb`**. The scored set is the 500-question `questions.jsonl` only.

---

## 3. How to run

Coverage snapshot (what has actually been scored): see **§6** below and [`README.md`](README.md).

Homebrew `python3` on this machine is 3.14 and does **not** have `enterpriserag`. Use `./er` from the package root (pyenv 3.12.10 + `PYTHONPATH=src`). Keep `ollama run qwen2.5:3b` running. `--model qwen2.5:3b` is already the default.

**Do not paste a list of `./er bench …` lines.** zsh will run them as a chain. `--smoke` and `--product ActionGenie` both write **`.data-herb`**. `--skip-ingest` after smoke scores the official 26 questions against the 8-doc fixture. `--official` still writes a local proxy score, then Salesforce `evaluate.py` 404s on Ollama (`response_format=json`). A bare `./er bench herb` ingests all 30 products (~38k docs) and starts 815 answerable questions at ~2–3 minutes each.

```bash
cd enterpriserag
chmod +x ./er   # once

# one-time: clone HERB + fetch ERB questions and 722 gold docs
./er bench setup

# ERB — local Qwen
./er bench erb --smoke --note "qwen2.5:3b"
./er bench erb --limit 2 --note "qwen2.5:3b"
./er bench erb --note "qwen2.5:3b"                 # official 500 vs gold docs
./er bench erb --full --note "qwen2.5:3b"          # ingest every *local* doc

# HERB — local Qwen (Salesforce 30-product corpus)
./er ingest-herb-fixture --memory
./er bench herb --smoke --note "qwen2.5:3b"
./er bench herb --product ActionGenie --note "qwen2.5:3b"
./er bench herb --product ActionGenie --mode ans --note "qwen2.5:3b"
./er bench herb --product ActionGenie --mode unans --note "qwen2.5:3b"
./er bench herb --product ActionGenie --skip-ingest --note "qwen2.5:3b"   # reuse .data-herb; only if that dir still holds ActionGenie
./er bench herb --product ActionGenie --official --note "qwen2.5:3b"     # Salesforce evaluate.py via Ollama (currently 404)
./er bench herb --note "qwen2.5:3b"                                      # all 30 products — long
./er eval --memory --data-dir .data-herb \
  --questions .benches/herb-repo/data --mode ans --product ActionGenie \
  --out herb-ans-answers.jsonl --herb-out herb_ans.json --model qwen2.5:3b
./er bench score herb_ans.json --benchmark herb

# ad-hoc
./er ask "What are the default upload size limits?"
./er eval --memory --data-dir .data \
  --questions src/enterpriserag/fixtures/corpus/questions.jsonl \
  --out answers.jsonl --model qwen2.5:3b

# living run log
./er bench history
./er bench history --no-write
./er bench record answers.jsonl.score.json --smoke --note "baseline"
```

Equivalent without `./er`:

```bash
PYTHONPATH=src ~/.pyenv/versions/3.12.10/bin/python3 \
  -m enterpriserag bench erb --smoke --model qwen2.5:3b --note "qwen2.5:3b"
```

Every `bench erb`, `bench herb`, and `bench score` **appends one JSON object** to `benchmark-runs.jsonl` (metrics, per-question rows, ingest counts, model, git SHA, `--note`) and rewrites the **Run history** section of this file. Tag a change with `--note "authority slack+10"` so later deltas make sense. `ENTERPRISERAG_BENCH_NOTE` is an equivalent env var. Override paths with `ENTERPRISERAG_RUNLOG` / `ENTERPRISERAG_BENCH_REPORT`.

Outputs:

| File | Meaning |
| --- | --- |
| `erb-answers.jsonl` / `erb-smoke-answers.jsonl` | `{question_id, answer, document_ids, latency_ms}` |
| `*.score.json` | local proxy metrics |
| `herb-ans-answers.jsonl`, `herb-unans-answers.jsonl` | JSONL copies |
| `herb_ans.json`, `herb_unans.json` | Salesforce `evaluate.py` shape (`question` / `answer` / `ground_truth` / `type`) |
| `benchmark-runs.jsonl` | append-only log of every scored run (committed) |
| `benchmark.md` → Run history | regenerated table + per-run details, including Δ vs the previous matching slice |

Bench data lives under `.benches/` (`ENTERPRISERAG_BENCH_DIR` overrides). Prediction files are gitignored; the run log is not.

---

## 4. EnterpriseRAG-Bench (ERB)

Fictional company **Redwood Inference**. Questions are multi-source enterprise search: tickets, wiki, Slack, mail, Drive, CRM, meetings, GitHub.

### 4.1 Official 500-question set

On disk: `.benches/erb-harness/questions.jsonl` (copied to `.benches/erb-data/questions.jsonl`).

Each row:

```json
{
  "question_id": "qst_0001",
  "question_type": "basic",
  "source_types": ["github"],
  "question": "...",
  "expected_doc_ids": ["dsid_..."],
  "gold_answer": "...",
  "answer_facts": ["...", "..."]
}
```

**Question types (500 total):**

| Type | N | Gold docs / Q | What it tests |
| --- | ---: | ---: | --- |
| `basic` | 175 | 1.00 | Single-hop fact lookup |
| `semantic` | 125 | 1.00 | Paraphrase / conceptual match, not keyword copy |
| `intra_document_reasoning` | 40 | 1.00 | Combine facts inside one document |
| `project_related` | 40 | 4.22 (max 9) | Multi-doc project / incident reconstruction |
| `constrained` | 30 | 1.43 | Filters (date, account, “only / except”) |
| `conflicting_info` | 20 | 2.00 | Two sources disagree; need both + a resolution |
| `completeness` | 20 | 6.50 (max 10) | Exhaustive list / full procedure |
| `miscellaneous` | 20 | 1.00 | Odd / low-signal workplace artifacts |
| `info_not_found` | 20 | 0 | Answer is not in the corpus — must abstain, cite nothing |
| `high_level` | 10 | 0 | Company-level thesis / mission (no gold doc ids) |

**Sources named on questions:** confluence 114, jira 100, slack 79, github 60, google_drive 60, linear 58, gmail 55, hubspot 34, fireflies 25.

**Conflict source pairs (20 questions):** mostly confluence vs google_drive (5), confluence vs linear (3), confluence vs fireflies (2), plus slack/jira/gmail/github/hubspot mixes. Two questions list a single source type.

**Gold document pool actually downloaded:** **722 unique `expected_doc_ids`** in `.benches/erb-data/documents.jsonl` (7.11MB, mean body ~3.3k chars).

| Gold source_type | Docs |
| --- | ---: |
| confluence | 214 |
| jira | 118 |
| slack | 79 |
| github | 65 |
| google_drive | 63 |
| linear | 60 |
| gmail | 58 |
| hubspot | 34 |
| fireflies | 31 |

`uuid_index.json` maps **511,958** dataset UUIDs → source paths (the full corpus index). Ingest still keeps gold ids only unless you supply more documents and pass `--full`.

**Download fallbacks** (no `datasets`/`lzma` required): GitHub raw `generated_data/sources/` → HuggingFace parquet scan → GitHub release `all_documents.zip` v1.0.0, gold ids only.

### 4.2 Extra questions (not in default `bench erb`)

`.benches/erb-harness/extra_questions.jsonl`: **100** `metadata` questions (owner, due date, reviewer, forecast close, etc.). Sources: jira 16, hubspot 16, google_drive 14, linear 14, confluence 12, github 11, fireflies 6, gmail 6, slack 5.

### 4.3 Smoke fixture (4 questions, 5 docs)

Bundled at `src/enterpriserag/fixtures/corpus/`. This is **not** the leaderboard set.

People: Ava Chen (CTO), Mateo Alvarez (VP Engineering). Projects: Project Phoenix, Redwood Runtime.

| ID | Type | Question (short) | Gold docs | Gold facts |
| --- | --- | --- | --- | --- |
| `qst_0001` | basic | Default multipart upload limits on OpenAI-compatible endpoints? | `dsid_upload` | 10 MiB / file, 50 MiB / request |
| `qst_0002` | conflicting_info | Is Project Phoenix delayed or on track? | `dsid_jira_track`, `dsid_slack_delay` | Slack delayed; Jira on track |
| `qst_0003` | completeness | List every Project Phoenix ticket or tracker document | `dsid_jira_track`, `dsid_linear_ticket`, `dsid_wiki` | PROJ-1, LIN-22, wiki index |
| `qst_0004` | info_not_found | Cafeteria menu next Friday? | ∅ | must abstain |

Fixture documents:

| ID | Source | Title |
| --- | --- | --- |
| `dsid_upload` | confluence | OpenAI-compatible multipart upload limits |
| `dsid_jira_track` | jira | PROJ-1 Phoenix launch tracker |
| `dsid_slack_delay` | slack | Phoenix status in #runtime |
| `dsid_linear_ticket` | linear | LIN-22 Phoenix batching follow-up |
| `dsid_wiki` | confluence | Project Phoenix document index |

### 4.4 Local ERB metrics

Implemented in `score.py` → `score_erb`. Official Onyx judge is separate (`--official` → `metrics_based_eval.py --no-correction`).

For each predicted row matched by `question_id`:

1. **Document recall** = `|expected ∩ predicted| / |expected|` (or 1 if both empty; 0 if gold empty but we cited something).
2. **Document precision** = `|expected ∩ predicted| / |predicted|` (1 if both empty).
3. **Fact completeness** = fraction of `answer_facts` whose tokens are ≥70% covered by the answer (tokenized `[a-z0-9]+`, length > 1).
4. **`info_not_found`:** completeness = 1 only if the model abstained **and** cited no docs.
5. **Per-question overall** = `correct × completeness`, where `correct` is 1 if completeness ≥ 0.5 (or the abstain rule above).
6. Report averages: overall, fact completeness, doc recall, doc precision, abstain accuracy on the `info_not_found` subset.

---

## 5. Salesforce HERB

Deep search over **heterogeneous, noisy, multi-hop** product workstreams (Slack, docs, meetings, URLs, PRs). Paper: even the best agentic RAG they tried averaged **32.96**. They flag retrieval as the bottleneck.

### 5.1 Shared metadata

| File | Count | Role |
| --- | ---: | --- |
| `data/metadata/employee.json` | **530** employees (`eid_…`) | Person directory |
| `data/metadata/customers_data.json` | **120** customers (`CUST-…`) | Customer / company directory |

Ingest always adds two synthetic confluence docs: `herb_employee_directory` and `herb_customer_directory`.

### 5.2 All 30 products

Local clone: `.benches/herb-repo/data/products/*.json`.

Each product JSON has: `team`, `customers`, `slack`, `documents`, `meeting_transcripts`, `meeting_chats`, `urls`, `prs`, `answerable_questions`, `unanswerable_questions`.

**Answerable question types (815):**

| `type` | N | Local scoring | Official Salesforce judge |
| --- | ---: | --- | --- |
| `person` | 260 | F1 of `eid_[a-z0-9]+` extracted from the answer vs gold ids | GPT-4 extracts employee ids, then set F1 |
| `content` | 238 | token-overlap fact coverage vs gold text blobs | GPT-4 Likert **0–100** vs reference |
| `pr` | 167 | F1 of `https?://…` URLs vs gold PR links | GPT-4 extracts PR links, set F1 |
| `company` | 130 | F1 of comma/semicolon/newline-split names vs gold companies | GPT-4 extracts company names, set F1 |
| `url` | 20 | same URL F1 as `pr` | GPT-4 extracts URLs, set F1 |

Unanswerable (**699**): no gold; local score is 1 iff the answer looks abstained. Official judge asks GPT-4 whether the answer addresses the question (Yes/No); “No” (including “not in context”) counts as correctly unanswered.

**Corpus counts (product JSON, 30 files):**

| Product | Ans | Unans | Slack | Docs | Meetings | Chats | URLs | PRs | Team | Customers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ActionGenie | 26 | 16 | 1084 | 15 | 15 | 5 | 21 | 120 | 66 | 26 |
| AnomalyForce | 35 | 27 | 944 | 10 | 9 | 0 | 17 | 103 | 68 | 16 |
| AutoTuneForce | 22 | 7 | 1168 | 15 | 10 | 0 | 22 | 115 | 34 | 22 |
| CoachForce | 22 | 12 | 1132 | 15 | 13 | 5 | 20 | 117 | 68 | 23 |
| CollaborateForce | 34 | 48 | 1539 | 10 | 10 | 0 | 24 | 179 | 68 | 27 |
| CollaborationForce | 28 | 19 | 868 | 15 | 11 | 5 | 17 | 96 | 57 | 21 |
| ConnectForce | 17 | 36 | 1001 | 15 | 15 | 5 | 20 | 98 | 56 | 33 |
| ContentForce | 18 | 41 | 1096 | 10 | 8 | 0 | 22 | 109 | 51 | 27 |
| ContextForce | 27 | 5 | 1039 | 15 | 9 | 0 | 21 | 109 | 24 | 26 |
| EdgeForce | 34 | 13 | 1005 | 15 | 9 | 0 | 20 | 114 | 24 | 24 |
| ExplainabilityForce | 18 | 22 | 1314 | 15 | 16 | 5 | 19 | 139 | 22 | 23 |
| FeedbackForce | 19 | 30 | 1027 | 15 | 14 | 5 | 20 | 114 | 58 | 22 |
| FlowForce | 32 | 15 | 893 | 15 | 8 | 0 | 20 | 99 | 24 | 30 |
| ForecastForce | 29 | 23 | 1100 | 15 | 10 | 0 | 29 | 128 | 34 | 34 |
| InsightForce | 17 | 13 | 1295 | 15 | 14 | 5 | 20 | 131 | 44 | 25 |
| KnowledgeForce | 24 | 40 | 1150 | 10 | 10 | 0 | 22 | 116 | 48 | 25 |
| LeadForce | 29 | 25 | 1283 | 15 | 9 | 0 | 25 | 142 | 24 | 25 |
| MonitorForce | 20 | 25 | 906 | 15 | 12 | 5 | 16 | 97 | 24 | 19 |
| PersonalizeForce | 39 | 27 | 984 | 10 | 8 | 0 | 21 | 112 | 46 | 24 |
| PitchForce | 39 | 20 | 1226 | 15 | 8 | 0 | 23 | 143 | 44 | 22 |
| ProposalForce | 26 | 23 | 1109 | 10 | 9 | 0 | 22 | 99 | 71 | 22 |
| SearchFlow | 43 | 32 | 1281 | 10 | 10 | 0 | 22 | 139 | 68 | 29 |
| SearchForce | 25 | 13 | 1223 | 15 | 9 | 0 | 26 | 120 | 33 | 20 |
| SecurityForce | 26 | 20 | 1098 | 10 | 7 | 0 | 21 | 106 | 56 | 20 |
| SentimentForce | 31 | 23 | 1158 | 15 | 10 | 0 | 24 | 127 | 24 | 28 |
| SummarizeForce | 25 | 46 | 1214 | 10 | 9 | 0 | 19 | 118 | 50 | 20 |
| SupportForce | 25 | 19 | 950 | 15 | 16 | 5 | 19 | 98 | 56 | 24 |
| TrendForce | 24 | 6 | 1028 | 15 | 10 | 0 | 25 | 94 | 24 | 15 |
| VizForce | 44 | 34 | 1416 | 10 | 10 | 0 | 22 | 165 | 78 | 22 |
| WorkFlowGenie | 17 | 19 | 1101 | 15 | 13 | 5 | 16 | 115 | 26 | 26 |
| **Total** | **815** | **699** | **33,632** | **400** | **321** | **50** | **635** | **3,562** | 1370* | 720* |

\* Team/customer IDs are repeated across products; unique people are the 530 + 120 metadata rows.

Product-local artifacts (slack+docs+meetings+chats+urls+prs) = **38,600**. Paper pool is 39,190; the gap is extra shared/metadata artifacts, not extra product JSON files.

**Answerable mix per product:**

| Product | person | content | company | pr | url |
| --- | ---: | ---: | ---: | ---: | ---: |
| ActionGenie | 12 | 6 | 7 | 1 | 0 |
| AnomalyForce | 12 | 9 | 7 | 6 | 1 |
| AutoTuneForce | 9 | 8 | 4 | 0 | 1 |
| CoachForce | 11 | 1 | 2 | 8 | 0 |
| CollaborateForce | 2 | 18 | 2 | 11 | 1 |
| CollaborationForce | 15 | 1 | 7 | 5 | 0 |
| ConnectForce | 5 | 4 | 2 | 6 | 0 |
| ContentForce | 2 | 13 | 2 | 0 | 1 |
| ContextForce | 12 | 4 | 4 | 6 | 1 |
| EdgeForce | 13 | 9 | 9 | 2 | 1 |
| ExplainabilityForce | 8 | 0 | 2 | 8 | 0 |
| FeedbackForce | 5 | 12 | 2 | 0 | 0 |
| FlowForce | 13 | 7 | 9 | 2 | 1 |
| ForecastForce | 9 | 7 | 4 | 8 | 1 |
| InsightForce | 8 | 7 | 2 | 0 | 0 |
| KnowledgeForce | 2 | 19 | 2 | 0 | 1 |
| LeadForce | 6 | 6 | 4 | 12 | 1 |
| MonitorForce | 8 | 4 | 2 | 6 | 0 |
| PersonalizeForce | 12 | 12 | 7 | 7 | 1 |
| PitchForce | 13 | 3 | 9 | 13 | 1 |
| ProposalForce | 5 | 18 | 2 | 0 | 1 |
| SearchFlow | 9 | 14 | 7 | 12 | 1 |
| SearchForce | 9 | 3 | 4 | 8 | 1 |
| SecurityForce | 8 | 9 | 2 | 6 | 1 |
| SentimentForce | 9 | 9 | 4 | 8 | 1 |
| SummarizeForce | 2 | 14 | 2 | 6 | 1 |
| SupportForce | 12 | 3 | 7 | 3 | 0 |
| TrendForce | 12 | 4 | 4 | 3 | 1 |
| VizForce | 9 | 14 | 7 | 13 | 1 |
| WorkFlowGenie | 8 | 0 | 2 | 7 | 0 |

How HERB types map into our planner: `person` / `company` / `pr` / `url` → intent `completeness`; `content` → `basic`; unanswerable → `info_not_found` (immediate abstain, no retrieve).

### 5.3 How a product is flattened into the graph

| HERB field | Graph `source_type` | Example |
| --- | --- | --- |
| `slack` (+ thread replies) | slack | channel + user + text |
| `documents` | confluence | market research / PRD-style pages |
| `meeting_transcripts` | fireflies | dated transcript + participants |
| `meeting_chats` | slack | sidebar chat on a meeting |
| `urls` | url | public writeups |
| `prs` | github | title, summary, reviews, merge state |

Every body is prefixed with `[product=ProductName]`. Default HERB ingest is **full product**, not gold-citation-only.

Question ids we emit: `herb_{Product}_ans_0001`, `herb_{Product}_unans_0001`, …

### 5.4 ActionGenie (the product currently on the official path)

**Official product JSON** (`--product ActionGenie`, not `--smoke`):

- 26 answerable + 16 unanswerable
- Types: 12 person, 6 content, 7 company, 1 pr, 0 url
- Mean **90 citations** per answerable question (deep multi-hop)
- Artifacts: 1084 Slack, 15 docs, 15 meetings, 5 meeting chats, 21 URLs, 120 PRs, 66 team, 26 customers

Examples:

- **person:** “Find employee IDs of the authors and key reviewers of the Market Research Report for the ActionGenie product?” Gold includes `eid_d96fb219`, `eid_2589c967`, `eid_ec3b5d65`, … (17 citations).
- **content:** “What new features related to integration with third-party Slack apps are added to ActionGenie?” (39 citations).
- **company:** companies hit by NLP routing bugs (DataSolutions, TechCorp, CloudSync; 55 citations).
- **pr:** “Find all PR links submitted by `eid_8c5414f1` to resolve bugs reported by TechCorp” → `…/pull/45`, `…/pull/48` (44 citations).
- **unanswerable:** “What are the employee IDs of team members who shared demos of ActionGenie's competitor products?”

This product was ingested once as **people=650, projects=11, documents=1262, chunks=1300, facts=538, relationships=9029**. Canonical predict+score: run `20260820T092948Z-herb-ActionGenie-ans` (26 Q, overall **0.000**, abstain 0.885, mean 16.95s) then `_unans` (16 Q, overall **1.000**, 1.3ms). Later `--skip-ingest` repeats after `--smoke` reused `.data-herb` and are not a second measurement. See §6.

### 5.5 HERB smoke fixture

`src/enterpriserag/fixtures/herb/` — **not** the 30-product set. Tiny ActionGenie:

| Split | N | Questions |
| --- | ---: | --- |
| answerable | 2 | person: authors of the Market Research Report (`eid_aaa111`, `eid_bbb222`); pr: TechCorp NLP PRs (`…/pull/45`) |
| unanswerable | 1 | competitor-demo employee ids |

Corpus: 2 people, 2 customers, 1 slack, 1 doc, 1 meeting, 1 chat, 1 url, 1 PR.

### 5.6 Local HERB metrics

`score_herb_json` on `herb_ans.json` / `herb_unans.json`. Filename containing `unans` (or missing `ground_truth`) selects the unanswerable rule.

Official `code/evaluate.py` pickles over the JSON you pass it; the harness copies `*.json.bak` first. Salesforce’s script calls `get_gpt4_response(..., response_format="json")`. `herb_ollama_eval.py` retargets that at local Ollama; on 20 Aug 2026 both ans and unans judges failed with `openai.NotFoundError: 404 page not found`. Local proxy scores still get written before the judge runs.

---

## 6. Results so far (20 August 2026)

What is scored lives in **Run history** at the bottom of this file (11 runs in `benchmark-runs.jsonl` as of this writing). This section is the coverage snapshot — same content as [`README.md`](README.md). Newest last in the table; **run 2/3 is the only clean ActionGenie ingest+eval**.

### 6.0 Coverage

| Track | Slice | Status | Local overall | Model |
| --- | --- | --- | ---: | --- |
| ERB smoke | 4 Q / 5 docs | **done** | **0.625** | gemma-4-31b-it |
| ERB 500 | 500 Q / 722 gold docs | **not run** | — | — |
| ERB 511k dump | published pool | **not ingested** | — | — |
| HERB smoke ans | 2 Q / 8 docs | **done** | **0.000** | qwen2.5:3b |
| HERB smoke unans | 1 Q | **done** | **1.000** | qwen2.5:3b |
| HERB ActionGenie ans | 26 Q / 1262 docs | **done** (canonical) | **0.000** | qwen2.5:3b |
| HERB ActionGenie unans | 16 Q | **done** (canonical) | **1.000** | qwen2.5:3b |
| HERB ActionGenie `--skip-ingest` | 26+16, runs 6–9 | **contaminated** | 0.000 / 1.000 | same `.data-herb` after smoke |
| HERB `--official` | runs 10–11 | **judge 404**; local proxy still recorded | 0.000 / 1.000 | Ollama, not GPT-4 |
| HERB 30 products | 38,602 docs ingested; 815 ans eval started | **in progress** | — | ~150–165s on Q1–Q4 |
| `--bge` | BGE reranker | **not installed** | — | lexical fallback |

`erb-answers.jsonl.score.json` (2 questions, overall 0.25) is a leftover predict file and is **not** in the run log.

### 6.1 ERB smoke — **done**

Command: `python3 -m enterpriserag bench erb --smoke`  
Ingest: people=2, projects=2, documents=5, chunks=5  
Score file: `erb-smoke-answers.jsonl.score.json` (also mirrored as `answers.jsonl.score.json` from an earlier `eval` on the same fixture).

| Metric | Score |
| --- | ---: |
| overall | **0.625** |
| fact completeness | 0.625 |
| document recall | **1.000** |
| document precision | 0.775 |
| abstain accuracy | **1.000** |

Per question:

| ID | Type | Recall | Precision | Extra docs | Facts | Abstained | Overall |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| qst_0001 | basic | 1.0 | 1.0 | 0 | 1.0 | no | **1.0** |
| qst_0002 | conflicting_info | 1.0 | 0.5 | 2 | 0.5 | no | **0.5** |
| qst_0003 | completeness | 1.0 | 0.6 | 2 | 0.0 | no | **0.0** |
| qst_0004 | info_not_found | 1.0 | 1.0 | 0 | 1.0 | yes | **1.0** |

Reading that:

- Retrieval found every gold doc (recall 1.0 everywhere).
- Conflicts and completeness over-cite (`dsid_wiki` / `dsid_linear_ticket` / `dsid_upload` leak into answers that should stay tighter).
- Completeness failed fact coverage (answer listed tickets but did not hit the gold fact strings “PROJ-1 exists”, “LIN-22 exists”, “wiki index exists” at the 70% token threshold).
- Abstain on cafeteria worked.

### 6.2 ERB official 500 — **not run yet**

Gold docs are on disk (722/722). Command when ready:

```bash
./er bench erb --limit 2 --note "erb-500 probe"
# then: ./er bench erb --note "erb-500 gold docs"
```

### 6.3 HERB ActionGenie — **done** (canonical = runs 2–3)

```bash
PYTHONPATH=src ~/.pyenv/versions/3.12.10/bin/python3 \
  -m enterpriserag bench herb --product ActionGenie \
  --note "qwen2.5:3b local sequential"
```

| Split | Q | Overall | Abstain | Mean latency | Wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| answerable | 26 | **0.000** | 0.885 | 16.95s | 440.9s |
| unanswerable | 16 | **1.000** | 1.000 | 1.3ms | 0.05s |

Answerable by type: company 7 / content 6 / pr 1 all abstain 1.000; person 12 abstain 0.750 (questions 0001, 0002, 0004 answered, fact F1 still 0). Gold citations: min 17, mean 90, max 299.

Why answerable is zero: local `person`/`pr`/`company` scores are regex F1 on `eid_*` / URLs / names. `generate.py` paraphrases from 5 chunks; `gate.py` then requires confidence ≥ 0.75. The employee directory holds the IDs; if it is not in those 5 chunks, no `eid_` can appear. Unanswerable 1.000 is the planner mapping those questions to `info_not_found` and skipping retrieve — not a quality win.

HERB smoke (runs 4–5) reproduced the same pattern on the 2+1 fixture: ans 0.000 (100% abstain), unans 1.000.

### 6.4 Skip-ingest repeats and `--official` — **do not treat as new numbers**

Runs 6–9: `--skip-ingest` after `--smoke` had already rewritten `.data-herb` with 8 fixture docs. Same 0.000 / 1.000, faster latency because the catalog was tiny.

Runs 10–11: `--official --skip-ingest`. Local proxy identical. Salesforce `evaluate.py` then 404’d on Ollama for both ans and unans (`kept a JSON copy at herb_*.json.bak`).

### 6.5 HERB all 30 — **ingest done, eval in progress**

A bare `./er bench herb --note "qwen2.5:3b"` (from the pasted command list) ingested **people=650, projects=40, documents=38602, chunks=39380** into `.data-herb` and started **815** answerable questions at ~150–165s each on Q1–Q4. That will take many hours. Kill it if you only wanted ActionGenie.

`--bge` has not been used. Official Onyx ERB judge has not been used.

---

## 7. What this number is (and is not)

Local scores let you iterate without a judge key. They are **not** the Onyx or Salesforce leaderboard:

- ERB local overall is a harsh 0/1 on “≥50% facts covered”, times completeness. Citation F1 is reported separately.
- HERB `content` locally is token overlap, not GPT-4 0–100 Likert.
- HERB entity types locally regex-extract ids/URLs/names; the official extractor is GPT-4.
- ERB default ingest is **gold documents only**, so the 500-question run is an easier retrieval pool than the published 511,962-doc setting.
- Bench graph is **MemoryGraph + hash embeddings**, not HydraDB + a real embedder. `--bge` is off unless you pass it.
- Unanswerable HERB questions never retrieve: planner intent is `info_not_found`, so we always emit the abstain string. That inflates local unanswerable accuracy relative to a system that tries and then refuses.
- `--smoke` and `--product` share `.data-herb`. Prediction files (`herb_ans.json`, `herb-ans-answers.jsonl`) are overwritten by the next HERB run; the run log is the source of truth.
- `--official` currently fails against Ollama with HTTP 404. A row tagged `official` in Run history still holds the **local proxy**, not a GPT-4 Salesforce score.

When a score file prints `(local proxy — official LLM judge is --official)`, that line is the contract.

Next code-side fix (not done): harvest `eid_*` / PR URLs / company names from retrieved text (including `herb_employee_directory`) and emit those strings instead of gated prose, then re-run **only** ActionGenie `--mode ans`.

<!-- run-history:start -->

## Run history

Auto-generated from `benchmark-runs.jsonl` every time `bench erb`, `bench herb`,
`bench score`, or `bench record` finishes. Newest last. Edit notes via `--note`,
not this table.

| # | When (UTC) | Track | Slice | Q | Overall | Δ overall | Facts | Recall | Prec | Abstain | Extra | Latency | Model |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 2026-08-20T08:12:32Z | ERB | smoke | 4 | 0.625 | — | 0.625 | 1.000 | 0.775 | 1.000 | 1.000 | — | gemma-4-31b-it |
| 2 | 2026-08-20T09:29:48Z | HERB | ActionGenie ans ablation=combined | 26 | 0.000 | — | 0.000 | — | — | — | 0.000 | 16952.5 | qwen2.5:3b |
| 3 | 2026-08-20T09:29:49Z | HERB | ActionGenie unans ablation=combined | 16 | 1.000 | — | 1.000 | — | — | 1.000 | 0.000 | 1.3 | qwen2.5:3b |
| 4 | 2026-08-20T09:36:37Z | HERB | smoke ans ablation=combined | 2 | 0.000 | — | 0.000 | — | — | — | 0.000 | 17051.7 | qwen2.5:3b |
| 5 | 2026-08-20T09:36:37Z | HERB | smoke unans ablation=combined | 1 | 1.000 | — | 1.000 | — | — | 1.000 | 0.000 | 0.1 | qwen2.5:3b |
| 6 | 2026-08-20T09:42:47Z | HERB | ActionGenie ans ablation=combined | 26 | 0.000 | 0 | 0.000 | — | — | — | 0.000 | 14086.0 | qwen2.5:3b |
| 7 | 2026-08-20T09:42:47Z | HERB | ActionGenie unans ablation=combined | 16 | 1.000 | 0 | 1.000 | — | — | 1.000 | 0.000 | 0.3 | qwen2.5:3b |
| 8 | 2026-08-20T09:47:02Z | HERB | ActionGenie ans ablation=combined | 26 | 0.000 | 0 | 0.000 | — | — | — | 0.000 | 9703.4 | qwen2.5:3b |
| 9 | 2026-08-20T09:47:07Z | HERB | ActionGenie unans ablation=combined | 16 | 1.000 | 0 | 1.000 | — | — | 1.000 | 0.000 | 0.3 | qwen2.5:3b |
| 10 | 2026-08-20T09:51:30Z | HERB | ActionGenie ans ablation=combined official | 26 | 0.000 | 0 | 0.000 | — | — | — | 0.000 | 10009.9 | qwen2.5:3b |
| 11 | 2026-08-20T09:51:30Z | HERB | ActionGenie unans ablation=combined official | 16 | 1.000 | 0 | 1.000 | — | — | 1.000 | 0.000 | 0.3 | qwen2.5:3b |

### Run details

#### 1. `20260820T081232Z-erb-smoke`

- CLI: `python3 -m enterpriserag bench erb --smoke --note "ERB smoke fixture, 20 Aug 2026. Recall 1.0; completeness missed gold fact strings; conflict over-cited."`
- Note: ERB smoke fixture, 20 Aug 2026. Recall 1.0; completeness missed gold fact strings; conflict over-cited.
- Score file: `/Users/shrianshjaiswal/cool/enterpriserag/answers.jsonl.score.json`

| Type | Q | Overall | Facts | Recall | Prec | Extra | Abstain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| basic | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 |
| completeness | 1 | 0.000 | 0.000 | 1.000 | 0.600 | 2.000 | 0.000 |
| conflicting_info | 1 | 0.500 | 0.500 | 1.000 | 0.500 | 2.000 | 0.000 |
| info_not_found | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 |

| ID | Type | Overall | Facts | Recall | Prec | Extra | Abstained | Latency ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| qst_0001 | basic | 1.000 | 1.000 | 1.000 | 1.000 | 0 | no | — |
| qst_0002 | conflicting_info | 0.500 | 0.500 | 1.000 | 0.500 | 2 | no | — |
| qst_0003 | completeness | 0.000 | 0.000 | 1.000 | 0.600 | 2 | no | — |
| qst_0004 | info_not_found | 1.000 | 1.000 | 1.000 | 1.000 | 0 | yes | — |

#### 2. `20260820T092948Z-herb-ActionGenie-ans`

- CLI: `python3 -m enterpriserag bench herb --product ActionGenie --mode ans --ablation combined --note "qwen2.5:3b local sequential"`
- Note: qwen2.5:3b local sequential
- Wall time: 440.9s
- Ingest: people=650, projects=11, documents=1262, chunks=1300, facts=538, relationships=9029
- Score file: `herb_ans.json.score.json`

| Type | Q | Overall | Facts | Recall | Prec | Extra | Abstain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| company | 7 | 0.000 | 0.000 | — | — | 0.000 | 1.000 |
| content | 6 | 0.000 | 0.000 | — | — | 0.000 | 1.000 |
| person | 12 | 0.000 | 0.000 | — | — | 0.000 | 0.750 |
| pr | 1 | 0.000 | 0.000 | — | — | 0.000 | 1.000 |

#### 3. `20260820T092949Z-herb-ActionGenie-unans`

- CLI: `python3 -m enterpriserag bench herb --product ActionGenie --mode unans --ablation combined --note "qwen2.5:3b local sequential"`
- Note: qwen2.5:3b local sequential
- Wall time: 0.1s
- Ingest: people=650, projects=11, documents=1262, chunks=1300, facts=538, relationships=9029
- Score file: `herb_unans.json.score.json`

| Type | Q | Overall | Facts | Recall | Prec | Extra | Abstain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| unanswerable | 16 | 1.000 | 1.000 | — | — | 0.000 | 1.000 |

| ID | Type | Overall | Facts | Recall | Prec | Extra | Abstained | Latency ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 0000 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.7 |
| 0001 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.0 |
| 0002 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 15.9 |
| 0003 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 1.1 |
| 0004 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.5 |
| 0005 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.8 |
| 0006 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.8 |
| 0007 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.4 |
| 0008 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.0 |
| 0009 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.0 |
| 0010 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.0 |
| 0011 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.0 |
| 0012 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.0 |
| 0013 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.0 |
| 0014 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.0 |
| 0015 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.0 |

#### 4. `20260820T093637Z-herb-smoke-ans`

- CLI: `python3 -m enterpriserag bench herb --smoke --mode ans --ablation combined --note "qwen2.5:3b"`
- Note: qwen2.5:3b
- Wall time: 34.1s
- Ingest: people=4, projects=3, documents=8, chunks=8, facts=1, relationships=36
- Score file: `herb_ans.json.score.json`

| Type | Q | Overall | Facts | Recall | Prec | Extra | Abstain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| person | 1 | 0.000 | 0.000 | — | — | 0.000 | 1.000 |
| pr | 1 | 0.000 | 0.000 | — | — | 0.000 | 1.000 |

| ID | Type | Overall | Facts | Recall | Prec | Extra | Abstained | Latency ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 0000 | person | 0.000 | 0.000 | — | — | 0 | yes | 16944.3 |
| 0001 | pr | 0.000 | 0.000 | — | — | 0 | yes | 17159.1 |

#### 5. `20260820T093637Z-herb-smoke-unans`

- CLI: `python3 -m enterpriserag bench herb --smoke --mode unans --ablation combined --note "qwen2.5:3b"`
- Note: qwen2.5:3b
- Wall time: 0.0s
- Ingest: people=4, projects=3, documents=8, chunks=8, facts=1, relationships=36
- Score file: `herb_unans.json.score.json`

| Type | Q | Overall | Facts | Recall | Prec | Extra | Abstain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| unanswerable | 1 | 1.000 | 1.000 | — | — | 0.000 | 1.000 |

| ID | Type | Overall | Facts | Recall | Prec | Extra | Abstained | Latency ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 0000 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.1 |

#### 6. `20260820T094247Z-herb-ActionGenie-ans`

- CLI: `python3 -m enterpriserag bench herb --product ActionGenie --mode ans --ablation combined --skip-ingest --note "qwen2.5:3b"`
- Note: qwen2.5:3b
- Wall time: 366.3s
- Score file: `herb_ans.json.score.json`

| Type | Q | Overall | Facts | Recall | Prec | Extra | Abstain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| company | 7 | 0.000 | 0.000 | — | — | 0.000 | 1.000 |
| content | 6 | 0.000 | 0.000 | — | — | 0.000 | 1.000 |
| person | 12 | 0.000 | 0.000 | — | — | 0.000 | 0.750 |
| pr | 1 | 0.000 | 0.000 | — | — | 0.000 | 1.000 |

#### 7. `20260820T094247Z-herb-ActionGenie-unans`

- CLI: `python3 -m enterpriserag bench herb --product ActionGenie --mode unans --ablation combined --skip-ingest --note "qwen2.5:3b"`
- Note: qwen2.5:3b
- Wall time: 0.0s
- Score file: `herb_unans.json.score.json`

| Type | Q | Overall | Facts | Recall | Prec | Extra | Abstain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| unanswerable | 16 | 1.000 | 1.000 | — | — | 0.000 | 1.000 |

| ID | Type | Overall | Facts | Recall | Prec | Extra | Abstained | Latency ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 0000 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.1 |
| 0001 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.0 |
| 0002 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 1.5 |
| 0003 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.8 |
| 0004 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.4 |
| 0005 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.8 |
| 0006 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.8 |
| 0007 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.4 |
| 0008 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.0 |
| 0009 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.0 |
| 0010 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.0 |
| 0011 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.1 |
| 0012 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.0 |
| 0013 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.0 |
| 0014 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.0 |
| 0015 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.0 |

#### 8. `20260820T094702Z-herb-ActionGenie-ans`

- CLI: `python3 -m enterpriserag bench herb --product ActionGenie --mode ans --ablation combined --skip-ingest --note "qwen2.5:3b"`
- Note: qwen2.5:3b
- Wall time: 252.4s
- Score file: `herb_ans.json.score.json`

| Type | Q | Overall | Facts | Recall | Prec | Extra | Abstain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| company | 7 | 0.000 | 0.000 | — | — | 0.000 | 1.000 |
| content | 6 | 0.000 | 0.000 | — | — | 0.000 | 1.000 |
| person | 12 | 0.000 | 0.000 | — | — | 0.000 | 0.750 |
| pr | 1 | 0.000 | 0.000 | — | — | 0.000 | 1.000 |

#### 9. `20260820T094707Z-herb-ActionGenie-unans`

- CLI: `python3 -m enterpriserag bench herb --product ActionGenie --mode unans --ablation combined --skip-ingest --note "qwen2.5:3b"`
- Note: qwen2.5:3b
- Wall time: 0.0s
- Score file: `herb_unans.json.score.json`

| Type | Q | Overall | Facts | Recall | Prec | Extra | Abstain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| unanswerable | 16 | 1.000 | 1.000 | — | — | 0.000 | 1.000 |

| ID | Type | Overall | Facts | Recall | Prec | Extra | Abstained | Latency ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 0000 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.2 |
| 0001 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.0 |
| 0002 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.9 |
| 0003 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.8 |
| 0004 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.4 |
| 0005 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.8 |
| 0006 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.8 |
| 0007 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.5 |
| 0008 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.0 |
| 0009 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.0 |
| 0010 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.0 |
| 0011 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.0 |
| 0012 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.0 |
| 0013 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.0 |
| 0014 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.1 |
| 0015 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.0 |

#### 10. `20260820T095130Z-herb-ActionGenie-ans`

- CLI: `python3 -m enterpriserag bench herb --product ActionGenie --mode ans --ablation combined --official --skip-ingest --note "qwen2.5:3b"`
- Note: qwen2.5:3b
- Wall time: 260.3s
- Score file: `herb_ans.json.score.json`

| Type | Q | Overall | Facts | Recall | Prec | Extra | Abstain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| company | 7 | 0.000 | 0.000 | — | — | 0.000 | 1.000 |
| content | 6 | 0.000 | 0.000 | — | — | 0.000 | 1.000 |
| person | 12 | 0.000 | 0.000 | — | — | 0.000 | 0.750 |
| pr | 1 | 0.000 | 0.000 | — | — | 0.000 | 1.000 |

#### 11. `20260820T095130Z-herb-ActionGenie-unans`

- CLI: `python3 -m enterpriserag bench herb --product ActionGenie --mode unans --ablation combined --official --skip-ingest --note "qwen2.5:3b"`
- Note: qwen2.5:3b
- Wall time: 0.0s
- Score file: `herb_unans.json.score.json`

| Type | Q | Overall | Facts | Recall | Prec | Extra | Abstain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| unanswerable | 16 | 1.000 | 1.000 | — | — | 0.000 | 1.000 |

| ID | Type | Overall | Facts | Recall | Prec | Extra | Abstained | Latency ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 0000 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.1 |
| 0001 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.0 |
| 0002 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 1.3 |
| 0003 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.8 |
| 0004 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.4 |
| 0005 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.7 |
| 0006 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.8 |
| 0007 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.5 |
| 0008 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.0 |
| 0009 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.0 |
| 0010 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.0 |
| 0011 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.0 |
| 0012 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.0 |
| 0013 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.0 |
| 0014 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.0 |
| 0015 | unanswerable | 1.000 | 1.000 | — | — | 0 | yes | 0.0 |

<!-- run-history:end -->
