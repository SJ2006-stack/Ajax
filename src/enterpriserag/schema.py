from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any, Mapping

import yaml

SOURCE_TYPES: tuple[str, ...] = (
    "slack",
    "gmail",
    "linear",
    "google_drive",
    "hubspot",
    "fireflies",
    "github",
    "jira",
    "confluence",
    "url",
)

DEFAULT_AUTHORITY: dict[str, int] = {
    "confluence": 90,
    "jira": 80,
    "linear": 70,
    "github": 60,
    "url": 55,
    "google_drive": 50,
    "fireflies": 40,
    "hubspot": 30,
    "gmail": 20,
    "slack": 10,
}

DEFAULT_AUTHORITY_FALLBACK = 1

PERSON_PROPS: tuple[str, ...] = ("name", "email", "handle", "canonical")
PROJECT_PROPS: tuple[str, ...] = ("name", "slug")
DOCUMENT_PROPS: tuple[str, ...] = (
    "source_id",
    "source_type",
    "path",
    "title",
    "timestamp",
    "authority",
)
CHUNK_PROPS: tuple[str, ...] = ("ord", "chunk_key")
FACT_PROPS: tuple[str, ...] = ("text", "polarity", "topic_key")
STATES_PROPS: tuple[str, ...] = ("source", "timestamp", "confidence", "authority")

REL_AUTHORED = "AUTHORED"
REL_MENTIONED_IN = "MENTIONED_IN"
REL_BELONGS_TO = "BELONGS_TO"
REL_PART_OF = "PART_OF"
REL_STATES = "STATES"
REL_NEAR_DUP_OF = "NEAR_DUP_OF"
REL_ALIAS_OF = "ALIAS_OF"

KIND_PERSON = "person"
KIND_PROJECT = "project"
KIND_DOCUMENT = "document"
KIND_CHUNK = "chunk"
KIND_FACT = "fact"
KIND_REL = "rel"

ABSTAIN_MESSAGE = (
    "I cannot find a reliable, verifiable answer to this query in the provided corpora."
)

CONFIDENCE_THRESHOLD = 0.75
MAX_WAVE_CANDIDATES = 300
BM25_TOP_K = 200
DENSE_TOP_K = 200
RRF_K = 60
GRAPH_RRF_WEIGHT = 1.0
BM25_RRF_WEIGHT = 2.0
DENSE_RRF_WEIGHT = 1.0
RERANK_CANDIDATE_CAP = 100
CONSERVATIVE_RERANK_CHUNKS = 12
CONSERVATIVE_RERANK_DOCS = 5
RERANK_CHUNKS = 20
RERANK_DOCS = 10
BROAD_RERANK_CHUNKS = 40
BROAD_RERANK_DOCS = 15
EXPAND_SEED_CAP = 5
EXPAND_BASE_CAP = 60
EXPAND_DOC_CAP = 40
EXPAND_LIMIT = 20
EXPAND_PATH_MAX_LEN = 3
UNWIND_BATCH = 100
# HydraDB rejects unbounded `*` and pins one snapshot per statement.
PATH_MAX_LEN = 2
PATH_COUNT = 50
PATH_RESULT_LIMIT = 50
CONSISTENCY_CAUSAL = "causal"
CONSISTENCY_STRONG = "strong"
WRITER_ROUTE_RETRIES = 8


class Intent(StrEnum):
    BASIC = "basic"
    SEMANTIC = "semantic"
    INTRA_DOC = "intra_doc"
    PROJECT = "project"
    CONSTRAINED = "constrained"
    CONFLICTING = "conflicting"
    COMPLETENESS = "completeness"
    MISC = "misc"
    HIGH_LEVEL = "high_level"
    INFO_NOT_FOUND = "info_not_found"


class AblationMode(StrEnum):
    BASELINE = "baseline"
    FUSION_ONLY = "fusion-only"
    RERANK_EXPANSION_ONLY = "rerank-expansion-only"
    CITATION_ONLY = "citation-only"
    COMBINED = "combined"


class AblationConfig:
    def __init__(self, mode: AblationMode | str = AblationMode.COMBINED) -> None:
        self.mode = mode if isinstance(mode, AblationMode) else AblationMode(mode)

    @property
    def weighted_fusion(self) -> bool:
        return self.mode in {AblationMode.FUSION_ONLY, AblationMode.COMBINED}

    @property
    def intent_rerank_expansion(self) -> bool:
        return self.mode in {AblationMode.RERANK_EXPANSION_ONLY, AblationMode.COMBINED}

    @property
    def citation_validation(self) -> bool:
        return self.mode in {AblationMode.CITATION_ONLY, AblationMode.COMBINED}


class EntityKind(StrEnum):
    PERSON = "person"
    PROJECT = "project"
    TICKET = "ticket"
    DOC = "doc"


_QUESTION_TYPE_ALIASES: dict[str, Intent] = {
    "basic": Intent.BASIC,
    "semantic": Intent.SEMANTIC,
    "intra_doc": Intent.INTRA_DOC,
    "intra-doc": Intent.INTRA_DOC,
    "intra-document reasoning": Intent.INTRA_DOC,
    "intra_document_reasoning": Intent.INTRA_DOC,
    "project": Intent.PROJECT,
    "project related": Intent.PROJECT,
    "project_related": Intent.PROJECT,
    "constrained": Intent.CONSTRAINED,
    "conflicting": Intent.CONFLICTING,
    "conflicting info": Intent.CONFLICTING,
    "conflicting_info": Intent.CONFLICTING,
    "completeness": Intent.COMPLETENESS,
    "misc": Intent.MISC,
    "miscellaneous": Intent.MISC,
    "high_level": Intent.HIGH_LEVEL,
    "high level": Intent.HIGH_LEVEL,
    "high-level": Intent.HIGH_LEVEL,
    "info_not_found": Intent.INFO_NOT_FOUND,
    "info not found": Intent.INFO_NOT_FOUND,
}


def parse_intent(value: str) -> Intent:
    key = value.strip().lower()
    if key in _QUESTION_TYPE_ALIASES:
        return _QUESTION_TYPE_ALIASES[key]
    try:
        return Intent(key)
    except ValueError as exc:
        raise ValueError(f"unknown intent: {value}") from exc


def extra_labels_for_source(source_type: str) -> tuple[str, ...]:
    if source_type in {"slack", "gmail"}:
        return ("Document", "Message")
    if source_type in {"linear", "jira", "github"}:
        return ("Document", "Ticket")
    if source_type == "fireflies":
        return ("Document", "Meeting")
    return ("Document",)


def load_authority_ranks(path: Path | None = None) -> dict[str, int]:
    ranks = dict(DEFAULT_AUTHORITY)
    if path is None or not path.exists():
        return ranks
    payload: Any = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, Mapping):
        return ranks
    raw = payload.get("ranks", payload)
    if isinstance(raw, Mapping):
        for key, value in raw.items():
            ranks[str(key)] = int(value)
    return ranks


def authority_for(source_type: str, ranks: Mapping[str, int] | None = None) -> int:
    table = ranks if ranks is not None else DEFAULT_AUTHORITY
    return int(table.get(source_type, DEFAULT_AUTHORITY_FALLBACK))
