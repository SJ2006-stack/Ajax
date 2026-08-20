from __future__ import annotations

import re
from dataclasses import dataclass

from enterpriserag.graph_store import DocHit, FactHit
from enterpriserag.llm import CloudLlmError, LlmClient
from enterpriserag.plan import QueryPlan

_REFUSAL_MARKERS = (
    "cannot find",
    "can't find",
    "i don't know",
    "i do not know",
    "no information",
    "not in the corpus",
    "not in the provided",
    "no supporting",
    "unable to answer",
    "don't have enough",
    "do not have enough",
    "no evidence",
)

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass(frozen=True)
class EvidenceSentence:
    text: str
    source_id: str


def looks_like_refusal(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in _REFUSAL_MARKERS)


def extract_evidence(llm: LlmClient, chunks: list[DocHit], trusted: list[FactHit]) -> list[EvidenceSentence]:
    """Preserve sentence-level text and provenance without an extra LLM call."""
    del llm
    evidence: list[EvidenceSentence] = []
    seen: set[tuple[str, str]] = set()
    for hit in chunks[:5]:
        for sentence in _SENTENCE_BOUNDARY.split(hit.text):
            text = sentence.strip(" \t\r\n-")
            if len(text) > 20:
                key = (hit.source_id, text.casefold())
                if key not in seen:
                    seen.add(key)
                    evidence.append(EvidenceSentence(text=text, source_id=hit.source_id))
    for fact in trusted:
        text = fact.text.strip()
        key = (fact.source_id, text.casefold())
        if text and key not in seen:
            seen.add(key)
            evidence.append(EvidenceSentence(text=text, source_id=fact.source_id))
    return evidence[:20]


def synthesize(
    llm: LlmClient,
    question: str,
    evidence_sentences: list[EvidenceSentence],
) -> str:
    evidence = "\n".join(
        f"- [{item.source_id}] {item.text}" for item in evidence_sentences
    )
    try:
        draft = llm.complete(
            "Synthesizer agent. Answer using only the supplied evidence sentences. "
            "Every material claim must be supported by one or more evidence sentences. "
            "Paraphrasing is allowed. Cite supporting source ids in square brackets. "
            "Do not introduce outside facts or cite unused sources. "
            "Do not say you cannot find the answer if sufficient evidence is present.",
            f"Question: {question}\nEvidence:\n{evidence}",
        )
    except CloudLlmError:
        return evidence.strip()
    cleaned = draft.strip()
    if not cleaned or looks_like_refusal(cleaned):
        return evidence.strip()
    return cleaned


def generate_answer(
    llm: LlmClient,
    plan: QueryPlan,
    documents: list[DocHit],
    trusted: list[FactHit],
) -> tuple[str, list[str], list[EvidenceSentence]]:
    evidence = extract_evidence(llm, documents, trusted)
    draft = synthesize(llm, plan.question, evidence)
    return draft, [], evidence
