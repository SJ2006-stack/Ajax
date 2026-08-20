from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from neo4j import READ_ACCESS, WRITE_ACCESS, Bookmarks, Driver, GraphDatabase
from neo4j.exceptions import Neo4jError

from enterpriserag.cypher import (
    RelWrite,
    VertexWrite,
    authored_docs_query,
    docs_by_source_id_query,
    expand_author_query,
    expand_project_query,
    facts_for_document_query,
    group_vertex_writes,
    hydrate_vertex_query,
    lookup_by_property_query,
    mentioned_docs_query,
    merge_relationships_query,
    merge_vertices_query,
    project_docs_query,
    rel_row,
    ss_paths_query,
    ticket_lookup_query,
    vertex_row,
)
from enterpriserag.graph_store import DocHit, FactHit
from enterpriserag.schema import (
    CONSISTENCY_CAUSAL,
    CONSISTENCY_STRONG,
    PATH_COUNT,
    PATH_MAX_LEN,
    PATH_RESULT_LIMIT,
    UNWIND_BATCH,
    WRITER_ROUTE_RETRIES,
)

_CONSISTENCIES = frozenset({CONSISTENCY_CAUSAL, CONSISTENCY_STRONG})


def routing_uri(uri: str, routed: bool) -> str:
    """Rewrite a direct Bolt URI to a routing URI so NotCellWriter can refresh."""
    if not routed:
        return uri
    prefixes = (
        ("bolt+ssc://", "neo4j+ssc://"),
        ("bolt+s://", "neo4j+s://"),
        ("bolt://", "neo4j://"),
    )
    for source, dest in prefixes:
        if uri.startswith(source):
            return dest + uri[len(source) :]
    return uri


def is_routing_retry(exc: BaseException) -> bool:
    code = str(getattr(exc, "code", "") or "")
    text = f"{code} {exc}".lower().replace("_", " ").replace("-", " ")
    compact = text.replace(" ", "")
    return (
        "notaleader" in compact
        or "not cell writer" in text
        or "notcellwriter" in compact
        or "databaseunavailable" in compact
    )


def is_fenced(exc: BaseException) -> bool:
    text = f"{getattr(exc, 'code', '')} {exc}".lower()
    return "fenced" in text.replace(" ", "")


def path_vertex_ids(value: Any) -> list[int]:
    nodes = getattr(value, "nodes", None)
    if nodes is not None:
        ids: list[int] = []
        for node in nodes:
            ids.extend(_node_ids(node))
        return ids
    if isinstance(value, dict):
        for key in ("nodes", "vertices", "path"):
            if key in value:
                return path_vertex_ids(value[key])
        vid = _as_int(value.get("id"))
        return [vid] if vid is not None else []
    if isinstance(value, (list, tuple)):
        ids = []
        for item in value:
            if isinstance(item, (int, str)):
                vid = _as_int(item)
                if vid is not None:
                    ids.append(vid)
            else:
                ids.extend(path_vertex_ids(item))
        return ids
    vid = _as_int(value)
    return [vid] if vid is not None else []


def bookmarks_from_raw(values: Sequence[str]) -> Bookmarks | None:
    cleaned = [item for item in values if item]
    if not cleaned:
        return None
    from_raw = getattr(Bookmarks, "from_raw", None)
    if callable(from_raw):
        return from_raw(cleaned)
    return Bookmarks(*cleaned)


def bookmarks_to_raw(bookmarks: Bookmarks | None) -> list[str]:
    if bookmarks is None:
        return []
    raw = getattr(bookmarks, "raw", None)
    if raw is None:
        return []
    return sorted(str(item) for item in raw)


def load_bookmark_payload(path: Path) -> tuple[list[str], str | None]:
    if not path.exists():
        return [], None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return [], None
    raw = payload.get("bookmarks") or []
    values = [str(item) for item in raw] if isinstance(raw, list) else []
    consistency = payload.get("consistency")
    return values, str(consistency) if consistency else None


def save_bookmark_payload(path: Path, bookmarks: Sequence[str], consistency: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"bookmarks": list(bookmarks), "consistency": consistency}),
        encoding="utf-8",
    )


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return None


def _node_ids(node: Any) -> list[int]:
    if hasattr(node, "get"):
        vid = _as_int(node.get("id"))
        if vid is not None:
            return [vid]
    props = getattr(node, "_properties", None) or getattr(node, "properties", None)
    if isinstance(props, dict):
        vid = _as_int(props.get("id"))
        if vid is not None:
            return [vid]
    vid = _as_int(getattr(node, "id", None))
    return [vid] if vid is not None else []


def _chunks(items: Sequence[Any], size: int) -> Iterator[Sequence[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _hit(record: Any, depth: int = 1) -> DocHit:
    return DocHit(
        vertex=int(record["id"]),
        source_id=str(record["source_id"] or ""),
        title=str(record["title"] or ""),
        source_type=str(record["source_type"] or ""),
        timestamp=int(record["timestamp"] or 0),
        authority=int(record["authority"] or 0),
        depth=depth,
        wave="graph",
    )


def _idempotency_key(step: str, payload: Any) -> str:
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()[:24]
    return f"{step}-{digest}"


class HydraClient:
    """Bolt client for graph-node: causal bookmarks, writer routing, one commit per RUN."""

    def __init__(
        self,
        uri: str = "bolt://127.0.0.1:7687",
        token: str = "",
        database: str = "default",
        user: str = "neo4j",
        consistency: str = CONSISTENCY_CAUSAL,
        routed: bool = False,
        bookmark_path: Path | None = None,
    ) -> None:
        if consistency not in _CONSISTENCIES:
            raise ValueError(f"consistency must be causal or strong, got {consistency!r}")
        self._database = database
        self._consistency = consistency
        self._bookmark_path = bookmark_path
        self._bookmarks: Bookmarks | None = None
        if bookmark_path is not None:
            stored, _stored_consistency = load_bookmark_payload(bookmark_path)
            self._bookmarks = bookmarks_from_raw(stored)
        self._driver: Driver = GraphDatabase.driver(
            routing_uri(uri, routed),
            auth=(user, token),
        )

    def close(self) -> None:
        self.persist_bookmarks()
        self._driver.close()

    def persist_bookmarks(self) -> None:
        if self._bookmark_path is None:
            return
        save_bookmark_payload(
            self._bookmark_path,
            bookmarks_to_raw(self._bookmarks),
            self._consistency,
        )

    def run(
        self,
        cypher: str,
        write: bool = False,
        step: str = "query",
        idempotency_key: str | None = None,
        **params: Any,
    ) -> list[dict[str, Any]]:
        records, _ = self._run_records(
            cypher,
            params,
            write=write,
            step=step,
            idempotency_key=idempotency_key,
        )
        return records

    def upsert_vertices(self, writes: Sequence[VertexWrite]) -> None:
        grouped = group_vertex_writes(writes)
        for labels, group in grouped.items():
            props = tuple(sorted({key for write in group for key in write.properties}))
            query = merge_vertices_query(labels, props)
            for batch in _chunks(group, UNWIND_BATCH):
                rows = [vertex_row(write) for write in batch]
                for row in rows:
                    for prop in props:
                        row.setdefault(prop, "")
                self._run_records(
                    query,
                    {"rows": rows},
                    write=True,
                    step="ingest.vertices",
                    idempotency_key=_idempotency_key("ingest.vertices", rows),
                )

    def upsert_relationships(self, rel_type: str, writes: Sequence[RelWrite]) -> None:
        if not writes:
            return
        props = tuple(sorted({key for write in writes for key in write.properties}))
        query = merge_relationships_query(rel_type, props)
        for batch in _chunks(list(writes), UNWIND_BATCH):
            rows = [rel_row(write) for write in batch]
            for row in rows:
                for prop in props:
                    row.setdefault(prop, "" if prop != "confidence" else 0.0)
            self._run_records(
                query,
                {"rows": rows},
                write=True,
                step=f"ingest.rel.{rel_type}",
                idempotency_key=_idempotency_key(f"ingest.rel.{rel_type}", rows),
            )

    def lookup_by_property(self, label: str, prop: str, value: str) -> list[int]:
        rows = self.run(lookup_by_property_query(label, prop), step="plan.lookup", value=value)
        return [int(row["id"]) for row in rows]

    def authored_docs(self, person_id: int) -> list[DocHit]:
        return [_hit(row) for row in self.run(authored_docs_query(), step="retrieve.authored", id=person_id)]

    def mentioned_docs(self, person_id: int) -> list[DocHit]:
        return [_hit(row) for row in self.run(mentioned_docs_query(), step="retrieve.mentioned", id=person_id)]

    def project_docs(self, project_id: int) -> list[DocHit]:
        return [_hit(row) for row in self.run(project_docs_query(), step="retrieve.project", id=project_id)]

    def ticket_by_source_id(self, source_id: str) -> list[DocHit]:
        return [_hit(row) for row in self.run(ticket_lookup_query(), step="retrieve.ticket", value=source_id)]

    def expand_paths(
        self,
        source_vertex: int,
        rel_type: str,
        max_len: int = PATH_MAX_LEN,
        direction: str = "both",
    ) -> list[DocHit]:
        if direction not in {"outgoing", "incoming", "both"}:
            raise ValueError(f"unsupported path direction: {direction}")
        try:
            rows = self.run(
                ss_paths_query(rel_type),
                step="expand.sspaths",
                sourceNode=source_vertex,
                maxLen=max_len,
                relDirection=direction,
                pathCount=PATH_COUNT,
                resultLimit=PATH_RESULT_LIMIT,
            )
        except Neo4jError as exc:
            if is_routing_retry(exc) or is_fenced(exc):
                raise
            return self._expand_paths_match(source_vertex, rel_type)
        ids: list[int] = []
        seen: set[int] = set()
        for row in rows:
            for vid in path_vertex_ids(row.get("path")):
                if vid == source_vertex or vid in seen:
                    continue
                seen.add(vid)
                ids.append(vid)
        hits: list[DocHit] = []
        for vid in ids:
            hydrated = self.run(hydrate_vertex_query(), step="expand.hydrate", id=vid)
            if not hydrated:
                continue
            record = hydrated[0]
            if not record.get("source_id"):
                continue
            hits.append(_hit(record, depth=max_len))
            if len(hits) >= PATH_RESULT_LIMIT:
                break
        return hits

    def expand_project(self, doc_id: int) -> list[DocHit]:
        return self.expand_paths(doc_id, "BELONGS_TO", max_len=PATH_MAX_LEN, direction="both")

    def expand_author(self, doc_id: int) -> list[DocHit]:
        return self.expand_paths(doc_id, "AUTHORED", max_len=PATH_MAX_LEN, direction="both")

    def facts_for_document(self, doc_id: int) -> list[FactHit]:
        rows = self.run(facts_for_document_query(), step="adjudicate.facts", id=doc_id)
        hits: list[FactHit] = []
        for row in rows:
            hits.append(
                FactHit(
                    fact_id=int(row["fact_id"]),
                    doc_id=int(row["doc_id"]),
                    source_id=str(row["source_id"]),
                    source_type=str(row["source_type"]),
                    text=str(row["text"]),
                    polarity=str(row["polarity"]),
                    topic_key=str(row["topic_key"]),
                    timestamp=int(row["timestamp"] or 0),
                    confidence=float(row["confidence"] or 0.0),
                    authority=int(row["authority"] or 0),
                )
            )
        return hits

    def docs_by_source_id(self, source_id: str) -> list[DocHit]:
        return [_hit(row) for row in self.run(docs_by_source_id_query(), step="retrieve.doc", value=source_id)]

    def _expand_paths_match(self, source_vertex: int, rel_type: str) -> list[DocHit]:
        if rel_type == "BELONGS_TO":
            rows = self.run(expand_project_query(), step="expand.match", id=source_vertex)
            return [_hit(row, depth=PATH_MAX_LEN) for row in rows]
        if rel_type == "AUTHORED":
            rows = self.run(expand_author_query(), step="expand.match", id=source_vertex)
            return [_hit(row, depth=PATH_MAX_LEN) for row in rows]
        return []

    def _tx_metadata(self, step: str, idempotency_key: str | None) -> dict[str, str]:
        metadata = {
            "hydradb.consistency": self._consistency,
            "hydradb.caller.step": step,
        }
        if idempotency_key:
            metadata["hydradb.idempotency_key"] = idempotency_key
        return metadata

    def _run_records(
        self,
        cypher: str,
        params: dict[str, Any],
        write: bool,
        step: str,
        idempotency_key: str | None,
    ) -> tuple[list[dict[str, Any]], Any]:
        attempts = WRITER_ROUTE_RETRIES if write else 1
        last_error: BaseException | None = None
        for attempt in range(attempts):
            try:
                return self._run_once(cypher, params, write, step, idempotency_key)
            except Neo4jError as exc:
                last_error = exc
                if is_fenced(exc) or not is_routing_retry(exc) or attempt + 1 >= attempts:
                    raise
                time.sleep(0.05 * (attempt + 1))
        assert last_error is not None
        raise last_error

    def _run_once(
        self,
        cypher: str,
        params: dict[str, Any],
        write: bool,
        step: str,
        idempotency_key: str | None,
    ) -> tuple[list[dict[str, Any]], Any]:
        session_kwargs: dict[str, Any] = {
            "database": self._database,
            "default_access_mode": WRITE_ACCESS if write else READ_ACCESS,
        }
        if self._bookmarks is not None:
            session_kwargs["bookmarks"] = self._bookmarks
        with self._driver.session(**session_kwargs) as session:
            result = session.run(
                cypher,
                params,
                metadata=self._tx_metadata(step, idempotency_key),
            )
            records = [dict(record) for record in result]
            summary = result.consume()
            latest = session.last_bookmarks()
            if bookmarks_to_raw(latest):
                self._bookmarks = latest
            return records, summary
