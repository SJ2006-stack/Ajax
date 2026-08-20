from __future__ import annotations

from enterpriserag.graph_store import DocHit
from enterpriserag.plan import QueryPlan
from enterpriserag.retrieve import expand_hits, fuse_hits, merge_hits, retrieve
from enterpriserag.schema import (
    AblationConfig,
    AblationMode,
    BM25_TOP_K,
    BROAD_RERANK_CHUNKS,
    BROAD_RERANK_DOCS,
    CONSERVATIVE_RERANK_CHUNKS,
    CONSERVATIVE_RERANK_DOCS,
    DENSE_TOP_K,
    EXPAND_DOC_CAP,
    EXPAND_PATH_MAX_LEN,
    Intent,
    PATH_MAX_LEN,
    RERANK_CANDIDATE_CAP,
    RERANK_CHUNKS,
    RERANK_DOCS,
    RRF_K,
)


def _hit(
    source_id: str,
    score: float,
    *,
    vertex: int = 1,
    source_type: str = "confluence",
) -> DocHit:
    return DocHit(
        vertex=vertex,
        source_id=source_id,
        title=source_id,
        source_type=source_type,
        timestamp=1,
        authority=90,
        text=source_id,
        score=score,
    )


class _ExpansionGraph:
    def __init__(self) -> None:
        self.calls: list[tuple[int, str, int, str]] = []

    def expand_paths(
        self,
        source_vertex: int,
        rel_type: str,
        max_len: int = PATH_MAX_LEN,
        direction: str = "both",
    ) -> list[DocHit]:
        self.calls.append((source_vertex, rel_type, max_len, direction))
        offset = len(self.calls) * 100
        return [_hit(f"expanded-{offset + index}", 0.2, vertex=offset + index) for index in range(20)]


class _CandidateCatalog:
    def __init__(self, hits: list[DocHit] | None = None) -> None:
        self.bm25_limit: int | None = None
        self.dense_limit: int | None = None
        self.hits = hits or []

    def search_bm25(self, query: str, limit: int) -> list[DocHit]:
        self.bm25_limit = limit
        return self.hits[:limit]

    def search_dense(self, query_vector: list[float], limit: int) -> list[DocHit]:
        self.dense_limit = limit
        return []

    def document_text(self, source_id: str) -> tuple[str, str]:
        return source_id, f"body for {source_id}"


class _Embedder:
    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] for _ in texts]


class _RecordingReranker:
    def __init__(self) -> None:
        self.passages: list[str] = []

    def score(self, query: str, passages: list[str]) -> list[float]:
        self.passages = passages
        return [1.0] * len(passages)


def test_merge_hits_keeps_max_score_per_document_and_applies_cap() -> None:
    hits = [
        _hit("doc-a", 0.2, vertex=1),
        _hit("doc-b", 0.7, vertex=2),
        _hit("doc-a", 0.9, vertex=3),
        _hit("", 1.0, vertex=4),
        _hit("doc-c", 0.6, vertex=5),
    ]

    merged = merge_hits(hits, cap=2)

    assert [(hit.source_id, hit.score, hit.vertex) for hit in merged] == [
        ("doc-a", 0.9, 3),
        ("doc-b", 0.7, 2),
    ]


def test_fuse_hits_weights_bm25_and_preserves_wave_rank_provenance() -> None:
    lexical = _hit("lexical", 0.1, vertex=1)
    shared_graph = _hit("shared", 99.0, vertex=2)
    shared_dense = _hit("shared", 0.9, vertex=3)

    fused = fuse_hits(
        [_hit("graph-only", 10.0), shared_graph],
        [lexical],
        [_hit("dense-only", 1.0), shared_dense],
    )

    assert [hit.source_id for hit in fused[:2]] == ["lexical", "shared"]
    assert fused[0].score == 2.0 / (RRF_K + 1)
    assert fused[0].wave == "bm25:1"
    assert fused[1].score == 2.0 / (RRF_K + 2)
    assert fused[1].wave == "graph:2,dense:2"


def test_fuse_hits_counts_duplicate_document_once_per_wave_and_applies_cap() -> None:
    fused = fuse_hits(
        [],
        [_hit("duplicate", 0.9), _hit("duplicate", 0.8), _hit("other", 0.7)],
        [],
        cap=1,
    )

    assert len(fused) == 1
    assert fused[0].source_id == "duplicate"
    assert fused[0].score == 2.0 / (RRF_K + 1)
    assert fused[0].wave == "bm25:1"


def test_retrieve_passes_configured_candidate_limits_to_search_waves() -> None:
    catalog = _CandidateCatalog()

    result = retrieve(
        QueryPlan(intent=Intent.BASIC, question="limits"),
        _ExpansionGraph(),
        catalog,
        _Embedder(),
    )

    assert result.documents == []
    assert catalog.bm25_limit == BM25_TOP_K == 200
    assert catalog.dense_limit == DENSE_TOP_K == 200


def test_expand_hits_skips_non_expanding_intents() -> None:
    graph = _ExpansionGraph()
    original = [_hit("doc-a", 0.8)]

    result = expand_hits(graph, QueryPlan(intent=Intent.BASIC), original)

    assert result is original
    assert graph.calls == []


def test_expand_hits_uses_depth_three_and_noise_cap_for_completeness() -> None:
    graph = _ExpansionGraph()
    original = [_hit("doc-a", 0.8)]

    result = expand_hits(graph, QueryPlan(intent=Intent.COMPLETENESS), original)

    assert len(result) == 1 + EXPAND_DOC_CAP
    assert result[0].source_id == "doc-a"
    assert len({hit.source_id for hit in result}) == 1 + EXPAND_DOC_CAP
    assert len(graph.calls) == 2
    assert PATH_MAX_LEN == 2
    assert all(max_len == EXPAND_PATH_MAX_LEN == 3 for _, _, max_len, _ in graph.calls)
    assert all(direction == "both" for _, _, _, direction in graph.calls)


def test_retrieve_reranks_at_most_100_candidates_and_caps_basic_outputs() -> None:
    catalog = _CandidateCatalog([_hit(f"doc-{index}", 1.0) for index in range(150)])
    reranker = _RecordingReranker()

    result = retrieve(
        QueryPlan(intent=Intent.BASIC, question="basic"),
        _ExpansionGraph(),
        catalog,
        _Embedder(),
        reranker=reranker,
    )

    assert len(reranker.passages) == RERANK_CANDIDATE_CAP == 100
    assert len(result.chunks) == CONSERVATIVE_RERANK_CHUNKS
    assert len(result.documents) == CONSERVATIVE_RERANK_DOCS


def test_retrieve_allows_larger_outputs_for_completeness_like_intents() -> None:
    catalog = _CandidateCatalog([_hit(f"doc-{index}", 1.0, vertex=index) for index in range(150)])

    for intent in (Intent.COMPLETENESS, Intent.PROJECT, Intent.HIGH_LEVEL):
        result = retrieve(
            QueryPlan(intent=intent, question="broad"),
            _ExpansionGraph(),
            catalog,
            _Embedder(),
            reranker=_RecordingReranker(),
        )

        assert len(result.chunks) == BROAD_RERANK_CHUNKS
        assert len(result.documents) == BROAD_RERANK_DOCS


def test_ablation_profiles_toggle_only_the_requested_layers() -> None:
    expected = {
        AblationMode.BASELINE: (False, False, False),
        AblationMode.FUSION_ONLY: (True, False, False),
        AblationMode.RERANK_EXPANSION_ONLY: (False, True, False),
        AblationMode.CITATION_ONLY: (False, False, True),
        AblationMode.COMBINED: (True, True, True),
    }
    for mode, toggles in expected.items():
        config = AblationConfig(mode)
        assert (
            config.weighted_fusion,
            config.intent_rerank_expansion,
            config.citation_validation,
        ) == toggles


def test_baseline_ablation_uses_max_merge_fixed_caps_and_no_expansion() -> None:
    graph = _ExpansionGraph()
    catalog = _CandidateCatalog([_hit(f"doc-{index}", 1.0, vertex=index) for index in range(30)])

    result = retrieve(
        QueryPlan(intent=Intent.COMPLETENESS, question="baseline"),
        graph,
        catalog,
        _Embedder(),
        reranker=_RecordingReranker(),
        ablation=AblationConfig(AblationMode.BASELINE),
    )

    assert graph.calls == []
    assert len(result.chunks) == RERANK_CHUNKS
    assert len(result.documents) == RERANK_DOCS


def test_retrieve_applies_gold_source_constraints_to_lexical_candidates() -> None:
    catalog = _CandidateCatalog(
        [
            _hit("relevant-ticket", 0.8, source_type="jira"),
            _hit("irrelevant-message", 1.0, source_type="slack"),
        ]
    )

    result = retrieve(
        QueryPlan(
            intent=Intent.COMPLETENESS,
            question="list every tracker",
            sources=["jira"],
        ),
        _ExpansionGraph(),
        catalog,
        _Embedder(),
        reranker=_RecordingReranker(),
    )

    assert [document.source_id for document in result.documents] == ["relevant-ticket"]
