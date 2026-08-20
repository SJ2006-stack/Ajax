from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, Sequence

from enterpriserag.cypher import RelWrite, VertexWrite
from enterpriserag.schema import PATH_MAX_LEN


@dataclass(frozen=True)
class DocHit:
    vertex: int
    source_id: str
    title: str
    source_type: str
    timestamp: int
    authority: int
    text: str = ""
    score: float = 0.0
    wave: str = ""
    depth: int = 1


@dataclass(frozen=True)
class FactHit:
    fact_id: int
    doc_id: int
    source_id: str
    source_type: str
    text: str
    polarity: str
    topic_key: str
    timestamp: int
    confidence: float
    authority: int


class GraphStore(Protocol):
    def upsert_vertices(self, writes: Sequence[VertexWrite]) -> None: ...

    def upsert_relationships(self, rel_type: str, writes: Sequence[RelWrite]) -> None: ...

    def lookup_by_property(self, label: str, prop: str, value: str) -> list[int]: ...

    def authored_docs(self, person_id: int) -> list[DocHit]: ...

    def mentioned_docs(self, person_id: int) -> list[DocHit]: ...

    def project_docs(self, project_id: int) -> list[DocHit]: ...

    def ticket_by_source_id(self, source_id: str) -> list[DocHit]: ...

    def expand_project(self, doc_id: int) -> list[DocHit]: ...

    def expand_author(self, doc_id: int) -> list[DocHit]: ...

    def expand_paths(
        self,
        source_vertex: int,
        rel_type: str,
        max_len: int = PATH_MAX_LEN,
        direction: str = "both",
    ) -> list[DocHit]: ...

    def facts_for_document(self, doc_id: int) -> list[FactHit]: ...

    def docs_by_source_id(self, source_id: str) -> list[DocHit]: ...

    def close(self) -> None: ...


@dataclass
class MemoryNode:
    labels: set[str] = field(default_factory=set)
    properties: dict[str, object] = field(default_factory=dict)


@dataclass
class MemoryRel:
    rel_type: str
    src: int
    dst: int
    rel_id: int
    properties: dict[str, object] = field(default_factory=dict)


class MemoryGraph:
    def __init__(self) -> None:
        self.nodes: dict[int, MemoryNode] = {}
        self.rels: list[MemoryRel] = []

    def upsert_vertices(self, writes: Sequence[VertexWrite]) -> None:
        for write in writes:
            node = self.nodes.setdefault(write.vertex, MemoryNode())
            node.labels.update(write.labels)
            node.properties.update(write.properties)
            node.properties["id"] = write.vertex

    def upsert_relationships(self, rel_type: str, writes: Sequence[RelWrite]) -> None:
        for write in writes:
            self.rels.append(
                MemoryRel(
                    rel_type=rel_type,
                    src=write.source_vertex,
                    dst=write.destination_vertex,
                    rel_id=write.relationship_vertex,
                    properties=dict(write.properties),
                )
            )

    def lookup_by_property(self, label: str, prop: str, value: str) -> list[int]:
        hits: list[int] = []
        for vertex, node in self.nodes.items():
            if label not in node.labels:
                continue
            if str(node.properties.get(prop, "")) == value:
                hits.append(vertex)
        return hits[:25]

    def _doc_hit(self, vertex: int, depth: int = 1) -> DocHit | None:
        node = self.nodes.get(vertex)
        if node is None or "Document" not in node.labels:
            return None
        return DocHit(
            vertex=vertex,
            source_id=str(node.properties.get("source_id", "")),
            title=str(node.properties.get("title", "")),
            source_type=str(node.properties.get("source_type", "")),
            timestamp=int(node.properties.get("timestamp", 0) or 0),
            authority=int(node.properties.get("authority", 0) or 0),
            depth=depth,
        )

    def _neighbors(self, src: int, rel_type: str) -> list[int]:
        return [rel.dst for rel in self.rels if rel.src == src and rel.rel_type == rel_type]

    def _incoming(self, dst: int, rel_type: str) -> list[int]:
        return [rel.src for rel in self.rels if rel.dst == dst and rel.rel_type == rel_type]

    def authored_docs(self, person_id: int) -> list[DocHit]:
        hits = [self._doc_hit(dst) for dst in self._neighbors(person_id, "AUTHORED")]
        return [hit for hit in hits if hit is not None][:100]

    def mentioned_docs(self, person_id: int) -> list[DocHit]:
        hits = [self._doc_hit(dst) for dst in self._neighbors(person_id, "MENTIONED_IN")]
        return [hit for hit in hits if hit is not None][:100]

    def project_docs(self, project_id: int) -> list[DocHit]:
        hits = [self._doc_hit(src) for src in self._incoming(project_id, "BELONGS_TO")]
        return [hit for hit in hits if hit is not None][:100]

    def ticket_by_source_id(self, source_id: str) -> list[DocHit]:
        hits: list[DocHit] = []
        for vertex, node in self.nodes.items():
            if "Ticket" not in node.labels:
                continue
            if str(node.properties.get("source_id", "")) == source_id:
                hit = self._doc_hit(vertex)
                if hit is not None:
                    hits.append(hit)
        return hits[:5]

    def expand_paths(
        self,
        source_vertex: int,
        rel_type: str,
        max_len: int = PATH_MAX_LEN,
        direction: str = "both",
    ) -> list[DocHit]:
        if direction not in {"outgoing", "incoming", "both"}:
            raise ValueError(f"unsupported path direction: {direction}")
        if max_len < 1:
            return []
        frontier = {source_vertex}
        seen = {source_vertex}
        hits: list[DocHit] = []
        for depth in range(1, max_len + 1):
            nxt: set[int] = set()
            for vertex in frontier:
                neighbors: list[int] = []
                if direction in {"outgoing", "both"}:
                    neighbors.extend(self._neighbors(vertex, rel_type))
                if direction in {"incoming", "both"}:
                    neighbors.extend(self._incoming(vertex, rel_type))
                for other in neighbors:
                    if other in seen:
                        continue
                    seen.add(other)
                    nxt.add(other)
                    hit = self._doc_hit(other, depth=depth)
                    if hit is not None:
                        hits.append(hit)
            frontier = nxt
            if not frontier:
                break
        return hits[:50]

    def expand_project(self, doc_id: int) -> list[DocHit]:
        return self.expand_paths(doc_id, "BELONGS_TO", max_len=PATH_MAX_LEN, direction="both")

    def expand_author(self, doc_id: int) -> list[DocHit]:
        return self.expand_paths(doc_id, "AUTHORED", max_len=PATH_MAX_LEN, direction="both")

    def facts_for_document(self, doc_id: int) -> list[FactHit]:
        hits: list[FactHit] = []
        for rel in self.rels:
            if rel.src != doc_id or rel.rel_type != "STATES":
                continue
            fact = self.nodes.get(rel.dst)
            doc = self.nodes.get(doc_id)
            if fact is None or doc is None:
                continue
            hits.append(
                FactHit(
                    fact_id=rel.dst,
                    doc_id=doc_id,
                    source_id=str(doc.properties.get("source_id", "")),
                    source_type=str(doc.properties.get("source_type", "")),
                    text=str(fact.properties.get("text", "")),
                    polarity=str(fact.properties.get("polarity", "true")),
                    topic_key=str(fact.properties.get("topic_key", "")),
                    timestamp=int(rel.properties.get("timestamp", 0) or 0),
                    confidence=float(rel.properties.get("confidence", 0.0) or 0.0),
                    authority=int(rel.properties.get("authority", 0) or 0),
                )
            )
        return hits[:50]

    def docs_by_source_id(self, source_id: str) -> list[DocHit]:
        hits: list[DocHit] = []
        for vertex, node in self.nodes.items():
            if "Document" not in node.labels:
                continue
            if str(node.properties.get("source_id", "")) == source_id:
                hit = self._doc_hit(vertex)
                if hit is not None:
                    hits.append(hit)
        return hits[:5]

    def close(self) -> None:
        return

    def save(self, path: Path) -> None:
        payload = {
            "nodes": {
                str(vertex): {
                    "labels": sorted(node.labels),
                    "properties": node.properties,
                }
                for vertex, node in self.nodes.items()
            },
            "rels": [
                {
                    "type": rel.rel_type,
                    "src": rel.src,
                    "dst": rel.dst,
                    "id": rel.rel_id,
                    "properties": rel.properties,
                }
                for rel in self.rels
            ],
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> MemoryGraph:
        graph = cls()
        if not path.exists():
            return graph
        payload = json.loads(path.read_text(encoding="utf-8"))
        for vertex, raw in payload.get("nodes", {}).items():
            graph.nodes[int(vertex)] = MemoryNode(
                labels=set(raw.get("labels") or []),
                properties=dict(raw.get("properties") or {}),
            )
        for raw in payload.get("rels", []):
            graph.rels.append(
                MemoryRel(
                    rel_type=str(raw["type"]),
                    src=int(raw["src"]),
                    dst=int(raw["dst"]),
                    rel_id=int(raw["id"]),
                    properties=dict(raw.get("properties") or {}),
                )
            )
        return graph
