from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class CypherDialectError(ValueError):
    pass


def require_ident(name: str, kind: str = "identifier") -> str:
    if not _IDENT.fullmatch(name):
        raise CypherDialectError(f"invalid Cypher {kind}: {name!r}")
    return name


def _set_clause(binding: str, labels: Sequence[str], properties: Sequence[str], row_alias: str) -> str:
    require_ident(binding)
    require_ident(row_alias)
    parts: list[str] = []
    for label in labels:
        parts.append(f"{binding}:{require_ident(label, 'label')}")
    for prop in properties:
        ident = require_ident(prop, "property")
        parts.append(f"{binding}.{ident} = {row_alias}.{ident}")
    return ", ".join(parts)


def merge_vertices_query(labels: Sequence[str], properties: Sequence[str]) -> str:
    if not labels:
        raise CypherDialectError("vertex MERGE requires at least one label")
    setter = _set_clause("n", labels, properties, "row")
    return f"UNWIND $rows AS row MERGE (n {{id: row.vertex}}) SET {setter}"


def merge_relationships_query(rel_type: str, properties: Sequence[str]) -> str:
    rel = require_ident(rel_type, "relationship type")
    setter = _set_clause("r", (), properties, "row")
    set_part = f" SET {setter}" if properties else ""
    return (
        "UNWIND $rows AS row "
        "MATCH (s {id: row.source_vertex}), (d {id: row.destination_vertex}) "
        f"MERGE (s)-[r:{rel} {{id: row.relationship_vertex}}]->(d)"
        f"{set_part}"
    )


def lookup_by_property_query(label: str, prop: str) -> str:
    lab = require_ident(label, "label")
    field = require_ident(prop, "property")
    return f"MATCH (n:{lab} {{{field}: $value}}) RETURN n.id AS id LIMIT 25"


def authored_docs_query() -> str:
    return (
        "MATCH (p {id: $id})-[:AUTHORED]->(d:Document) "
        "RETURN d.id AS id, d.source_id AS source_id, d.title AS title, "
        "d.source_type AS source_type, d.timestamp AS timestamp, d.authority AS authority "
        "LIMIT 100"
    )


def mentioned_docs_query() -> str:
    return (
        "MATCH (p {id: $id})-[:MENTIONED_IN]->(d:Document) "
        "RETURN d.id AS id, d.source_id AS source_id, d.title AS title, "
        "d.source_type AS source_type, d.timestamp AS timestamp, d.authority AS authority "
        "LIMIT 100"
    )


def project_docs_query() -> str:
    return (
        "MATCH (d:Document)-[:BELONGS_TO]->(p {id: $id}) "
        "RETURN d.id AS id, d.source_id AS source_id, d.title AS title, "
        "d.source_type AS source_type, d.timestamp AS timestamp, d.authority AS authority "
        "LIMIT 100"
    )


def ticket_lookup_query() -> str:
    return (
        "MATCH (d:Ticket {source_id: $value}) "
        "RETURN d.id AS id, d.source_id AS source_id, d.title AS title, "
        "d.source_type AS source_type, d.timestamp AS timestamp, d.authority AS authority "
        "LIMIT 5"
    )


def expand_project_query() -> str:
    return (
        "MATCH (d {id: $id})-[:BELONGS_TO]->(p:Project) "
        "MATCH (related:Document)-[:BELONGS_TO]->(p) "
        "RETURN related.id AS id, related.source_id AS source_id, related.title AS title, "
        "related.source_type AS source_type, related.timestamp AS timestamp, "
        "related.authority AS authority "
        "LIMIT 50"
    )


def expand_author_query() -> str:
    return (
        "MATCH (d {id: $id})<-[:AUTHORED]-(person)-[:AUTHORED]->(related:Document) "
        "RETURN related.id AS id, related.source_id AS source_id, related.title AS title, "
        "related.source_type AS source_type, related.timestamp AS timestamp, "
        "related.authority AS authority "
        "LIMIT 50"
    )


def ss_paths_query(rel_type: str) -> str:
    """Single-source native path procedure. Rel types stay in the query text."""
    rel = require_ident(rel_type, "relationship type")
    return (
        f"CALL algo.SSpaths({{sourceNode: $sourceNode, relTypes: ['{rel}'], "
        "maxLen: $maxLen, relDirection: $relDirection, pathCount: $pathCount, "
        "resultLimit: $resultLimit}) YIELD path RETURN path"
    )


def hydrate_vertex_query() -> str:
    return (
        "MATCH (n {id: $id}) "
        "RETURN n.id AS id, n.source_id AS source_id, n.title AS title, "
        "n.source_type AS source_type, n.timestamp AS timestamp, n.authority AS authority "
        "LIMIT 1"
    )


def facts_for_document_query() -> str:
    return (
        "MATCH (d {id: $id})-[r:STATES]->(f:Fact) "
        "RETURN d.id AS doc_id, d.source_id AS source_id, d.source_type AS source_type, "
        "f.id AS fact_id, f.text AS text, f.polarity AS polarity, f.topic_key AS topic_key, "
        "r.timestamp AS timestamp, r.confidence AS confidence, r.authority AS authority "
        "LIMIT 50"
    )


def docs_by_source_id_query() -> str:
    return (
        "MATCH (d:Document {source_id: $value}) "
        "RETURN d.id AS id, d.source_id AS source_id, d.title AS title, "
        "d.source_type AS source_type, d.timestamp AS timestamp, d.authority AS authority "
        "LIMIT 5"
    )


def document_where_sources_query(source_count: int) -> str:
    if source_count < 1:
        raise CypherDialectError("source filter needs at least one source")
    clauses = " OR ".join(f"d.source_type = $s{i}" for i in range(source_count))
    return (
        "MATCH (d:Document) "
        f"WHERE {clauses} "
        "RETURN d.id AS id, d.source_id AS source_id, d.title AS title, "
        "d.source_type AS source_type, d.timestamp AS timestamp, d.authority AS authority "
        "LIMIT 50"
    )


@dataclass
class VertexWrite:
    vertex: int
    labels: tuple[str, ...]
    properties: dict[str, Any]


@dataclass
class RelWrite:
    source_vertex: int
    destination_vertex: int
    relationship_vertex: int
    properties: dict[str, Any] = field(default_factory=dict)


def vertex_row(write: VertexWrite) -> dict[str, Any]:
    row: dict[str, Any] = {"vertex": write.vertex}
    row.update(write.properties)
    return row


def rel_row(write: RelWrite) -> dict[str, Any]:
    row: dict[str, Any] = {
        "source_vertex": write.source_vertex,
        "destination_vertex": write.destination_vertex,
        "relationship_vertex": write.relationship_vertex,
    }
    row.update(write.properties)
    return row


def group_vertex_writes(writes: Sequence[VertexWrite]) -> dict[tuple[str, ...], list[VertexWrite]]:
    grouped: dict[tuple[str, ...], list[VertexWrite]] = {}
    for write in writes:
        grouped.setdefault(write.labels, []).append(write)
    return grouped
