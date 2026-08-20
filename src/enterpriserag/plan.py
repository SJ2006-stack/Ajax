from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from enterpriserag.graph_store import GraphStore
from enterpriserag.llm import CloudLlmError, LlmClient, parse_json_object
from enterpriserag.schema import EntityKind, Intent, parse_intent

STOPWORDS = {
    "a",
    "an",
    "the",
    "of",
    "for",
    "to",
    "in",
    "on",
    "and",
    "or",
    "is",
    "are",
    "was",
    "were",
    "what",
    "which",
    "who",
    "whom",
    "when",
    "where",
    "how",
    "does",
    "do",
    "did",
    "with",
    "from",
    "that",
    "this",
    "about",
}


@dataclass
class EntitySlot:
    kind: EntityKind
    surface: str
    vertex: int | None = None


@dataclass
class QueryPlan:
    intent: Intent
    entities: list[EntitySlot] = field(default_factory=list)
    time_range: tuple[int, int] = (0, 0)
    sources: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    question: str = ""


def heuristic_intent(question: str) -> Intent:
    text = question.lower()
    if any(token in text for token in ("cannot find", "not in the corpus", "unknown", "cafeteria menu")):
        return Intent.INFO_NOT_FOUND
    if any(token in text for token in ("all ", "every ", "list every", "complete list", "exhaust")):
        return Intent.COMPLETENESS
    if any(token in text for token in ("conflict", "contradict", "disagree", "or is it")):
        return Intent.CONFLICTING
    if "project" in text:
        return Intent.PROJECT
    if any(token in text for token in ("only", "except", "not the", "rather than")):
        return Intent.CONSTRAINED
    if any(token in text for token in ("overview", "high level", "in general")):
        return Intent.HIGH_LEVEL
    return Intent.BASIC


def keyword_list(question: str) -> list[str]:
    tokens = [token.lower() for token in re.findall(r"[A-Za-z0-9_\-]+", question)]
    return [token for token in tokens if token not in STOPWORDS and len(token) > 1][:16]


def _parse_entity_kind(raw: object) -> EntityKind:
    text = str(raw or "doc")
    try:
        return EntityKind(text)
    except ValueError:
        return EntityKind.DOC


def plan_query(
    question: str,
    llm: LlmClient,
    graph: GraphStore | None = None,
    question_type: str | None = None,
) -> QueryPlan:
    """Layer 1: slot plan in process; HydraDB lookups pin one causal snapshot."""
    intent = parse_intent(question_type) if question_type else heuristic_intent(question)
    payload: dict[str, object] = {}
    if question_type is None:
        try:
            payload = parse_json_object(
                llm.complete(
                    (
                        "Parse the enterprise question into JSON with keys "
                        "intent, entities, time_range, sources, keywords. "
                        "intent must be one of basic, semantic, intra_doc, project, constrained, "
                        "conflicting, completeness, misc, high_level, info_not_found. "
                        "entities is a list of {kind, surface}."
                    ),
                    question,
                )
            )
        except CloudLlmError:
            payload = {}
        raw_intent = payload.get("intent")
        if isinstance(raw_intent, str):
            try:
                intent = parse_intent(raw_intent)
            except ValueError:
                intent = heuristic_intent(question)
    keywords = payload.get("keywords")
    if not isinstance(keywords, list) or not keywords:
        keywords = keyword_list(question)
    sources_raw = payload.get("sources")
    sources = [str(item) for item in sources_raw] if isinstance(sources_raw, list) else []
    time_raw = payload.get("time_range")
    start = 0
    end = 0
    if isinstance(time_raw, dict):
        start = int(time_raw.get("start") or 0)
        end = int(time_raw.get("end") or 0)
    entities: list[EntitySlot] = []
    raw_entities = payload.get("entities")
    if isinstance(raw_entities, list):
        for item in raw_entities:
            if not isinstance(item, dict):
                continue
            surface = str(item.get("surface") or "").strip()
            if not surface:
                continue
            entities.append(EntitySlot(kind=_parse_entity_kind(item.get("kind")), surface=surface))
    if not entities:
        entities = _entities_from_question(question, graph)
    if graph is not None:
        for entity in entities:
            entity.vertex = _resolve_entity(graph, entity)
    return QueryPlan(
        intent=intent,
        entities=entities,
        time_range=(start, end),
        sources=sources,
        keywords=[str(item) for item in keywords],
        question=question,
    )


EID_RE = re.compile(r"\beid_[0-9a-f]+\b", re.I)
CUST_RE = re.compile(r"\bCUST-\d+\b")


def _entities_from_question(question: str, graph: GraphStore | None) -> list[EntitySlot]:
    tickets = re.findall(r"\b[A-Z]{2,10}-\d+\b", question)
    entities = [EntitySlot(kind=EntityKind.TICKET, surface=ticket) for ticket in tickets]
    for eid in EID_RE.findall(question):
        entities.append(EntitySlot(kind=EntityKind.PERSON, surface=eid))
    for cust in CUST_RE.findall(question):
        entities.append(EntitySlot(kind=EntityKind.PERSON, surface=cust))
    if graph is None:
        return entities
    for pattern in re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b", question):
        if graph.lookup_by_property("Person", "name", pattern):
            entities.append(EntitySlot(kind=EntityKind.PERSON, surface=pattern))
        elif graph.lookup_by_property("Project", "name", pattern):
            entities.append(EntitySlot(kind=EntityKind.PROJECT, surface=pattern))
    return entities


def _resolve_entity(graph: GraphStore, entity: EntitySlot) -> int | None:
    kind = entity.kind
    if kind is EntityKind.PERSON:
        hits = graph.lookup_by_property("Person", "name", entity.surface)
        if not hits:
            hits = graph.lookup_by_property("Person", "email", entity.surface.lower())
        if not hits:
            hits = graph.lookup_by_property("Person", "handle", entity.surface)
        return hits[0] if hits else None
    if kind is EntityKind.PROJECT:
        hits = graph.lookup_by_property("Project", "name", entity.surface)
        if not hits:
            hits = graph.lookup_by_property("Project", "slug", entity.surface.lower())
        return hits[0] if hits else None
    if kind is EntityKind.TICKET:
        docs = graph.ticket_by_source_id(entity.surface)
        return docs[0].vertex if docs else None
    if kind is EntityKind.DOC:
        docs = graph.docs_by_source_id(entity.surface)
        return docs[0].vertex if docs else None
    raise AssertionError(f"unhandled entity kind: {kind}")


def plan_to_json(plan: QueryPlan) -> str:
    return json.dumps(
        {
            "intent": plan.intent.value,
            "entities": [
                {"kind": entity.kind.value, "surface": entity.surface, "id": entity.vertex}
                for entity in plan.entities
            ],
            "time_range": {"start": plan.time_range[0], "end": plan.time_range[1]},
            "sources": plan.sources,
            "keywords": plan.keywords,
        }
    )
