from __future__ import annotations

import re
from dataclasses import dataclass

from enterpriserag.generate import EvidenceSentence, looks_like_refusal
from enterpriserag.graph_store import DocHit, FactHit
from enterpriserag.plan import QueryPlan
from enterpriserag.schema import ABSTAIN_MESSAGE, CONFIDENCE_THRESHOLD, AblationConfig, Intent

_WORD = re.compile(r"[a-z0-9]+(?:[._/-][a-z0-9]+)*", re.IGNORECASE)
_CITATION = re.compile(r"\[([^\]]+)\]|\(\s*via\s+([^)]+)\)", re.IGNORECASE)
_SOURCE_ID = re.compile(r"\bdsid_[a-z0-9._/-]+\b", re.IGNORECASE)
_CLAIM_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+|\s+(?:and|but|while|whereas)\s+", re.IGNORECASE)
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "this",
    "to",
    "was",
    "were",
    "will",
    "with",
}
_ALIASES = {
    "allow": "permit",
    "allowed": "permit",
    "allows": "permit",
    "can": "permit",
    "employee": "employee",
    "employees": "employee",
    "home": "remote",
    "maximum": "max",
    "may": "permit",
    "permitted": "permit",
    "remotely": "remote",
    "staff": "employee",
    "weekly": "week",
    "workers": "employee",
}


@dataclass(frozen=True)
class ClaimValidation:
    supported: bool
    document_ids: list[str]
    unsupported_claims: list[str]


def _token_set(text: str) -> set[str]:
    return {part for part in text.lower().split() if part}


def evidence_overlap(answer: str, documents: list[DocHit], trusted: list[FactHit] | None = None) -> float:
    answer_tokens = _token_set(answer)
    if not answer_tokens:
        return 0.0
    parts = [doc.text or doc.title for doc in documents[:10]]
    if trusted:
        parts.extend(fact.text for fact in trusted)
    corpus = _token_set(" ".join(parts))
    if not corpus:
        return 0.0
    return len(answer_tokens.intersection(corpus)) / len(answer_tokens)


def source_consensus(documents: list[DocHit]) -> float:
    types = {doc.source_type for doc in documents if doc.source_type}
    if len(types) >= 2:
        return 1.0
    if len(types) == 1:
        return 0.5
    return 0.0


def rerank_mean(documents: list[DocHit]) -> float:
    if not documents:
        return 0.0
    values = [max(0.0, min(1.0, float(doc.score))) for doc in documents[:3]]
    return sum(values) / len(values)


def depth_prior(depth: int) -> float:
    if depth <= 1:
        return 1.0
    if depth == 2:
        return 0.75
    return 0.5


def confidence_score(
    answer: str,
    documents: list[DocHit],
    depth: int,
    trusted: list[FactHit],
) -> float:
    overlap = evidence_overlap(answer, documents, trusted)
    rerank = rerank_mean(documents)
    depth_score = depth_prior(depth)
    score = 0.5 * overlap + 0.35 * rerank + 0.15 * depth_score
    if trusted:
        score = min(1.0, score + 0.1)
    if source_consensus(documents) >= 1.0:
        score = min(1.0, score + 0.05)
    return score


def should_abstain(
    plan: QueryPlan,
    score: float,
    draft: str = "",
    documents: list[DocHit] | None = None,
    trusted: list[FactHit] | None = None,
) -> bool:
    if plan.intent is Intent.INFO_NOT_FOUND:
        return True
    docs = documents or []
    facts = trusted or []
    if not docs and not facts:
        return True
    if looks_like_refusal(draft) and not facts:
        return True
    return score < CONFIDENCE_THRESHOLD


def _normalized_tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for match in _WORD.finditer(text.casefold()):
        token = match.group(0).strip("._/-")
        if not token or token in _STOPWORDS or token.startswith("dsid_"):
            continue
        if token.endswith("ies") and len(token) > 4:
            token = f"{token[:-3]}y"
        elif token.endswith("ing") and len(token) > 5:
            token = token[:-3]
        elif token.endswith("ed") and len(token) > 4:
            token = token[:-2]
        elif token.endswith("s") and len(token) > 3:
            token = token[:-1]
        tokens.add(_ALIASES.get(token, token))
    return tokens


def _material_claims(answer: str) -> list[str]:
    claims: list[str] = []
    for part in _CLAIM_BOUNDARY.split(answer):
        cleaned = _CITATION.sub("", part).strip(" \t\r\n-*•")
        if len(_normalized_tokens(cleaned)) >= 2:
            claims.append(cleaned)
    return claims


def _cited_source_ids(claim: str) -> set[str]:
    return {match.group(0) for match in _SOURCE_ID.finditer(claim)}


def _support_score(claim: str, evidence: str) -> float:
    claim_tokens = _normalized_tokens(claim)
    evidence_tokens = _normalized_tokens(evidence)
    if not claim_tokens or not evidence_tokens:
        return 0.0
    claim_numbers = {token for token in claim_tokens if any(char.isdigit() for char in token)}
    if not claim_numbers.issubset(evidence_tokens):
        return 0.0
    return len(claim_tokens & evidence_tokens) / len(claim_tokens)


def validate_claims(draft: str, evidence: list[EvidenceSentence]) -> ClaimValidation:
    """Map each material claim to sentence evidence and return only used sources."""
    claims = _material_claims(draft)
    if not claims:
        return ClaimValidation(supported=False, document_ids=[], unsupported_claims=[])
    available_ids = {item.source_id for item in evidence if item.source_id}
    used_ids: list[str] = []
    unsupported: list[str] = []
    for raw_claim in _CLAIM_BOUNDARY.split(draft):
        claim = _CITATION.sub("", raw_claim).strip(" \t\r\n-*•")
        if claim not in claims:
            continue
        cited_ids = _cited_source_ids(raw_claim)
        if not cited_ids.issubset(available_ids):
            unsupported.append(claim)
            continue
        candidates = [item for item in evidence if not cited_ids or item.source_id in cited_ids]
        best = max(candidates, key=lambda item: _support_score(claim, item.text), default=None)
        if best is None or _support_score(claim, best.text) < 0.6:
            unsupported.append(claim)
            continue
        if best.source_id and best.source_id not in used_ids:
            used_ids.append(best.source_id)
    return ClaimValidation(
        supported=not unsupported and bool(used_ids),
        document_ids=used_ids if not unsupported else [],
        unsupported_claims=unsupported,
    )


def gated_answer(
    plan: QueryPlan,
    draft: str,
    documents: list[DocHit],
    depth: int,
    trusted: list[FactHit],
    evidence: list[EvidenceSentence],
    ablation: AblationConfig | None = None,
) -> tuple[str, float, bool, list[str]]:
    """Layer 6 abstention: local 0.75 gate; the engine does not decide to answer."""
    score = confidence_score(draft, documents, depth, trusted)
    config = ablation or AblationConfig()
    validation = validate_claims(draft, evidence) if config.citation_validation else None
    unsupported = validation is not None and not validation.supported
    if unsupported or should_abstain(
        plan,
        score,
        draft=draft,
        documents=documents,
        trusted=trusted,
    ):
        return ABSTAIN_MESSAGE, score, True, []
    if validation is not None:
        return draft, score, False, validation.document_ids
    document_ids = list(dict.fromkeys(doc.source_id for doc in documents if doc.source_id))
    return draft, score, False, document_ids
