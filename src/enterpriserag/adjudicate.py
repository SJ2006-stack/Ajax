from __future__ import annotations

from collections import defaultdict

from enterpriserag.graph_store import DocHit, FactHit, GraphStore
from enterpriserag.llm import LlmClient
from enterpriserag.schema import Intent


def collect_facts(graph: GraphStore, documents: list[DocHit]) -> list[FactHit]:
    """Layer 4 evidence: STATES rows from the same pinned snapshot as retrieval."""
    facts: list[FactHit] = []
    for doc in documents:
        facts.extend(graph.facts_for_document(doc.vertex))
    return facts


def _pick(group: list[FactHit], llm: LlmClient | None) -> FactHit:
    ranked = sorted(group, key=lambda fact: (fact.authority, fact.timestamp, fact.confidence), reverse=True)
    if len(ranked) == 1:
        return ranked[0]
    top, second = ranked[0], ranked[1]
    if top.authority != second.authority or top.timestamp != second.timestamp:
        return top
    del llm
    return top


def adjudicate(
    graph: GraphStore,
    documents: list[DocHit],
    intent: Intent,
    llm: LlmClient | None = None,
) -> tuple[list[DocHit], list[FactHit]]:
    facts = collect_facts(graph, documents)
    if not facts:
        return documents, []
    grouped: dict[str, list[FactHit]] = defaultdict(list)
    for fact in facts:
        grouped[fact.topic_key or fact.text.lower()].append(fact)
    trusted: list[FactHit] = []
    dropped_ids: set[str] = set()
    for group in grouped.values():
        winner = _pick(group, llm)
        if winner.polarity == "false":
            continue
        trusted.append(winner)
        if intent is Intent.CONFLICTING:
            for fact in group:
                if fact.source_id != winner.source_id:
                    dropped_ids.add(fact.source_id)
    if intent is not Intent.CONFLICTING:
        return documents, trusted
    kept = [doc for doc in documents if doc.source_id not in dropped_ids]
    if not kept:
        return documents, trusted
    return kept, trusted
