"""Six RAG layers on HydraDB graph-node.

HydraDB keeps S3 (or a local directory) as the only durable copy. This package is
replaceable compute: Bolt into `graph-node`, never into `graph-indexer`. Indexes
are accelerators; CSC+WAL overlay stays correct when the indexer is behind.

0. Ingest — one bounded server commit per UNWIND batch; caller-scoped idempotency;
   causal bookmark after WAL durability.
1. Plan — slots in process; entity ids resolved with MATCH on the pinned snapshot.
2. Retrieve — graph MATCH + local BM25/dense (HydraDB stores no embeddings).
3. Expand — bounded `CALL algo.SSpaths`; completeness-like intents use maxLen 3.
4. Adjudicate — STATES properties from the same snapshot, not a mixed epoch.
5. Generate / 6. Abstain — local; the engine does not synthesize answers.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from enterpriserag.adjudicate import adjudicate
from enterpriserag.gate import gated_answer
from enterpriserag.generate import generate_answer
from enterpriserag.graph_store import GraphStore
from enterpriserag.llm import LlmClient
from enterpriserag.plan import plan_query
from enterpriserag.retrieve import BgeReranker, LexicalReranker, RetrievalResult, make_reranker, retrieve
from enterpriserag.schema import ABSTAIN_MESSAGE, AblationConfig, Intent
from enterpriserag.stores import Embedder, LocalCatalog


@dataclass
class AnswerRow:
    question_id: str
    answer: str
    document_ids: list[str]
    confidence: float
    abstained: bool
    intent: str
    latency_ms: float = 0.0


def answer_question(
    question: str,
    graph: GraphStore,
    catalog: LocalCatalog,
    llm: LlmClient,
    embedder: Embedder,
    question_id: str = "",
    question_type: str | None = None,
    question_sources: list[str] | None = None,
    prefer_bge: bool = False,
    reranker: LexicalReranker | BgeReranker | None = None,
    ablation: AblationConfig | None = None,
) -> AnswerRow:
    started_at = time.perf_counter()
    plan = plan_query(question, llm, graph=graph, question_type=question_type)
    if question_sources:
        plan.sources = list(dict.fromkeys(question_sources))
    if plan.intent is Intent.INFO_NOT_FOUND:
        return AnswerRow(
            question_id=question_id,
            answer=ABSTAIN_MESSAGE,
            document_ids=[],
            confidence=0.0,
            abstained=True,
            intent=plan.intent.value,
            latency_ms=(time.perf_counter() - started_at) * 1000,
        )
    ranker = reranker or make_reranker(prefer_bge=prefer_bge)
    result: RetrievalResult = retrieve(
        plan,
        graph,
        catalog,
        embedder,
        reranker=ranker,
        ablation=ablation,
    )
    documents, trusted = adjudicate(graph, result.documents, plan.intent, llm=llm)
    draft, extra_keywords, evidence = generate_answer(llm, plan, documents, trusted)
    if extra_keywords:
        plan.keywords = list(dict.fromkeys(plan.keywords + extra_keywords))
        result = retrieve(plan, graph, catalog, embedder, reranker=ranker, ablation=ablation)
        documents, trusted = adjudicate(graph, result.documents, plan.intent, llm=llm)
        draft, extra_keywords, evidence = generate_answer(llm, plan, documents, trusted)
    answer, score, abstained, doc_ids = gated_answer(
        plan,
        draft,
        documents,
        result.depth,
        trusted,
        evidence,
        ablation=ablation,
    )
    return AnswerRow(
        question_id=question_id,
        answer=answer,
        document_ids=doc_ids,
        confidence=score,
        abstained=abstained,
        intent=plan.intent.value,
        latency_ms=(time.perf_counter() - started_at) * 1000,
    )


def write_answers_jsonl(path: Path, rows: list[AnswerRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(
                    {
                        "question_id": row.question_id,
                        "answer": row.answer,
                        "document_ids": row.document_ids,
                        "latency_ms": row.latency_ms,
                    }
                )
                + "\n"
            )
