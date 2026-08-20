from __future__ import annotations

import re
from dataclasses import dataclass, replace

from enterpriserag.graph_store import DocHit, GraphStore
from enterpriserag.plan import STOPWORDS, QueryPlan
from enterpriserag.schema import (
    AblationConfig,
    BM25_RRF_WEIGHT,
    BM25_TOP_K,
    BROAD_RERANK_CHUNKS,
    BROAD_RERANK_DOCS,
    CONSERVATIVE_RERANK_CHUNKS,
    CONSERVATIVE_RERANK_DOCS,
    DENSE_RRF_WEIGHT,
    DENSE_TOP_K,
    EXPAND_BASE_CAP,
    EXPAND_DOC_CAP,
    EXPAND_LIMIT,
    EXPAND_PATH_MAX_LEN,
    EXPAND_SEED_CAP,
    EntityKind,
    GRAPH_RRF_WEIGHT,
    Intent,
    MAX_WAVE_CANDIDATES,
    REL_AUTHORED,
    REL_BELONGS_TO,
    RERANK_CANDIDATE_CAP,
    RERANK_CHUNKS,
    RERANK_DOCS,
    RRF_K,
)
from enterpriserag.stores import Embedder, LocalCatalog

try:
    from sentence_transformers import CrossEncoder
except Exception:
    CrossEncoder = None  # type: ignore[misc, assignment]

BROAD_INTENTS = frozenset({Intent.COMPLETENESS, Intent.PROJECT, Intent.HIGH_LEVEL})


def fts_query(keywords: list[str], question: str) -> str:
    tokens = keywords or re.findall(r"[A-Za-z0-9_]+", question)
    cleaned = [token for token in tokens if token.isalnum() or "_" in token]
    if not cleaned:
        return ""
    return " OR ".join(cleaned[:12])


class LexicalReranker:
    def score(self, query: str, passages: list[str]) -> list[float]:
        q_tokens = {
            token
            for token in query.lower().split()
            if token not in STOPWORDS and len(token) > 2
        }
        scores: list[float] = []
        for passage in passages:
            p_tokens = {
                token
                for token in passage.lower().split()
                if token not in STOPWORDS and len(token) > 2
            }
            if not q_tokens or not p_tokens:
                scores.append(0.0)
                continue
            overlap = len(q_tokens.intersection(p_tokens))
            scores.append(overlap / max(len(q_tokens), 1))
        return scores


class BgeReranker:
    def __init__(self) -> None:
        if CrossEncoder is None:
            raise RuntimeError("sentence-transformers is not installed")
        self._model = CrossEncoder("BAAI/bge-reranker-v2-m3")

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        pairs = [(query, passage) for passage in passages]
        raw = self._model.predict(pairs)
        return [float(value) for value in raw]


def bge_available() -> bool:
    return CrossEncoder is not None


def make_reranker(prefer_bge: bool = False) -> LexicalReranker | BgeReranker:
    if prefer_bge:
        try:
            return BgeReranker()
        except Exception as exc:
            print(f"reranker: lexical fallback ({exc})", flush=True)
            return LexicalReranker()
    return LexicalReranker()


def merge_hits(hits: list[DocHit], cap: int = MAX_WAVE_CANDIDATES) -> list[DocHit]:
    merged: dict[str, DocHit] = {}
    for hit in hits:
        if not hit.source_id:
            continue
        existing = merged.get(hit.source_id)
        if existing is None or hit.score > existing.score:
            merged[hit.source_id] = hit
    ranked = sorted(merged.values(), key=lambda item: item.score, reverse=True)
    return ranked[:cap]


def fuse_hits(
    graph_hits: list[DocHit],
    bm25_hits: list[DocHit],
    dense_hits: list[DocHit],
    *,
    cap: int = MAX_WAVE_CANDIDATES,
    rrf_k: int = RRF_K,
    graph_weight: float = GRAPH_RRF_WEIGHT,
    bm25_weight: float = BM25_RRF_WEIGHT,
    dense_weight: float = DENSE_RRF_WEIGHT,
) -> list[DocHit]:
    """Fuse ranked retrieval waves while preserving each document's wave ranks."""
    if cap <= 0:
        return []
    if rrf_k < 0:
        raise ValueError("rrf_k must be non-negative")

    scores: dict[str, float] = {}
    representatives: dict[str, DocHit] = {}
    provenance: dict[str, list[str]] = {}
    best_ranks: dict[str, int] = {}
    waves = (
        ("graph", graph_hits, graph_weight),
        ("bm25", bm25_hits, bm25_weight),
        ("dense", dense_hits, dense_weight),
    )
    for wave, hits, weight in waves:
        seen_in_wave: set[str] = set()
        for rank, hit in enumerate(hits, start=1):
            source_id = hit.source_id
            if not source_id or source_id in seen_in_wave:
                continue
            seen_in_wave.add(source_id)
            scores[source_id] = scores.get(source_id, 0.0) + weight / (rrf_k + rank)
            provenance.setdefault(source_id, []).append(f"{wave}:{rank}")
            best_ranks[source_id] = min(rank, best_ranks.get(source_id, rank))
            existing = representatives.get(source_id)
            if existing is None or (not existing.text and hit.text):
                representatives[source_id] = hit

    fused = [
        replace(
            representatives[source_id],
            score=score,
            wave=",".join(provenance[source_id]),
        )
        for source_id, score in scores.items()
    ]
    fused.sort(
        key=lambda hit: (
            -hit.score,
            best_ranks[hit.source_id],
            hit.source_id,
        )
    )
    return fused[:cap]


def graph_wave(graph: GraphStore, plan: QueryPlan) -> list[DocHit]:
    """Layer 2 graph wave: MATCH against one pinned HydraDB snapshot (causal bookmark)."""
    hits: list[DocHit] = []
    for entity in plan.entities:
        if entity.vertex is None:
            continue
        kind = entity.kind
        if kind is EntityKind.PERSON:
            hits.extend(graph.authored_docs(entity.vertex))
            hits.extend(graph.mentioned_docs(entity.vertex))
        elif kind is EntityKind.PROJECT:
            hits.extend(graph.project_docs(entity.vertex))
        elif kind is EntityKind.TICKET:
            hits.extend(graph.ticket_by_source_id(entity.surface))
        elif kind is EntityKind.DOC:
            hits.extend(graph.docs_by_source_id(entity.surface))
        else:
            raise AssertionError(f"unhandled entity kind: {kind}")
    if plan.sources:
        filtered = [hit for hit in hits if hit.source_type in set(plan.sources)]
        if filtered:
            hits = filtered
    start, end = plan.time_range
    if end > start:
        hits = [hit for hit in hits if start <= hit.timestamp <= end]
    return [replace(hit, wave="graph", score=max(hit.score, 0.5)) for hit in hits]


def expand_hits(graph: GraphStore, plan: QueryPlan, hits: list[DocHit]) -> list[DocHit]:
    """Layer 3: bounded depth-3 expansion for completeness-like intents."""
    if plan.intent not in BROAD_INTENTS:
        return hits
    extra: list[DocHit] = []
    for hit in hits[:EXPAND_SEED_CAP]:
        extra.extend(
            graph.expand_paths(
                hit.vertex,
                REL_BELONGS_TO,
                max_len=EXPAND_PATH_MAX_LEN,
                direction="both",
            )[
                :EXPAND_LIMIT
            ]
        )
        extra.extend(
            graph.expand_paths(
                hit.vertex,
                REL_AUTHORED,
                max_len=EXPAND_PATH_MAX_LEN,
                direction="both",
            )[
                :EXPAND_LIMIT
            ]
        )
    base = hits[:EXPAND_BASE_CAP]
    expanded: list[DocHit] = []
    seen = {hit.source_id for hit in base}
    for hit in merge_hits(extra, cap=EXPAND_DOC_CAP):
        if not hit.source_id or hit.source_id in seen:
            continue
        seen.add(hit.source_id)
        expanded.append(hit)
        if len(expanded) >= EXPAND_DOC_CAP:
            break
    return (base + expanded)[:RERANK_CANDIDATE_CAP]


def output_caps(intent: Intent) -> tuple[int, int]:
    if intent is Intent.BASIC:
        return CONSERVATIVE_RERANK_CHUNKS, CONSERVATIVE_RERANK_DOCS
    if intent in BROAD_INTENTS:
        return BROAD_RERANK_CHUNKS, BROAD_RERANK_DOCS
    return RERANK_CHUNKS, RERANK_DOCS


@dataclass
class RetrievalResult:
    documents: list[DocHit]
    chunks: list[DocHit]
    depth: int


def retrieve(
    plan: QueryPlan,
    graph: GraphStore,
    catalog: LocalCatalog,
    embedder: Embedder,
    reranker: LexicalReranker | BgeReranker | None = None,
    ablation: AblationConfig | None = None,
) -> RetrievalResult:
    if plan.intent is Intent.INFO_NOT_FOUND:
        return RetrievalResult(documents=[], chunks=[], depth=1)
    ranker = reranker or LexicalReranker()
    query_text = fts_query(plan.keywords, plan.question)
    query_vector = embedder.embed([plan.question])[0]
    graph_hits = graph_wave(graph, plan)
    bm25_hits = catalog.search_bm25(query_text, limit=BM25_TOP_K)
    dense_hits = catalog.search_dense(query_vector, limit=DENSE_TOP_K)
    allowed_sources = set(plan.sources)
    if allowed_sources:
        bm25_hits = [hit for hit in bm25_hits if hit.source_type in allowed_sources]
        dense_hits = [hit for hit in dense_hits if hit.source_type in allowed_sources]
    config = ablation or AblationConfig()
    if config.weighted_fusion:
        merged = fuse_hits(graph_hits, bm25_hits, dense_hits)
    else:
        merged = merge_hits(graph_hits + bm25_hits + dense_hits)
    if config.intent_rerank_expansion:
        merged = expand_hits(graph, plan, merged)
    if allowed_sources:
        merged = [hit for hit in merged if hit.source_type in allowed_sources]
    candidates = merged[:RERANK_CANDIDATE_CAP]
    passages = [hit.text or hit.title for hit in candidates]
    scores = ranker.score(plan.question, passages) if passages else []
    reranked = [
        replace(hit, score=float(score), wave=hit.wave or "rerank")
        for hit, score in zip(candidates, scores, strict=False)
    ]
    reranked.sort(key=lambda item: item.score, reverse=True)
    if config.intent_rerank_expansion:
        chunk_cap, document_cap = output_caps(plan.intent)
    else:
        chunk_cap, document_cap = RERANK_CHUNKS, RERANK_DOCS
    chunks = reranked[:chunk_cap]
    documents: list[DocHit] = []
    seen: set[str] = set()
    for hit in reranked:
        if hit.source_id in seen:
            continue
        title, body = catalog.document_text(hit.source_id)
        documents.append(replace(hit, text=f"{title}\n\n{body}" if body else hit.text))
        seen.add(hit.source_id)
        if len(documents) >= document_cap:
            break
    if plan.intent not in BROAD_INTENTS and documents:
        top = documents[0].score
        floor = max(0.12, 0.45 * top)
        trimmed = [doc for doc in documents if doc.score >= floor]
        documents = trimmed or documents[:1]
    depth = max((hit.depth for hit in documents), default=1)
    return RetrievalResult(documents=documents, chunks=chunks, depth=depth)
