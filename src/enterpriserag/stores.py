from __future__ import annotations

import hashlib
import math
import sqlite3
import struct
import threading
from pathlib import Path
from typing import Protocol, Sequence

from enterpriserag.graph_store import DocHit
from enterpriserag.schema import BM25_TOP_K, DENSE_TOP_K

try:
    import lancedb
except ImportError:
    lancedb = None  # type: ignore[assignment]


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class HashEmbedder:
    """Deterministic bag-of-hash embeddings for tests and offline ingest."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dim
            tokens = text.lower().split()
            if not tokens:
                vectors.append(vec)
                continue
            for token in tokens:
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest, "little") % self.dim
                vec[idx] += 1.0
            norm = math.sqrt(sum(value * value for value in vec)) or 1.0
            vectors.append([value / norm for value in vec])
        return vectors


def _blob(vector: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vector)}f", *vector)


def _unblob(data: bytes) -> list[float]:
    count = len(data) // 4
    return list(struct.unpack(f"<{count}f", data))


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    n1 = math.sqrt(sum(a * a for a in left)) or 1.0
    n2 = math.sqrt(sum(b * b for b in right)) or 1.0
    return dot / (n1 * n2)


class LocalCatalog:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._lock = threading.Lock()
        self._autocommit = True
        self._dense_cache: list[tuple[str, str, list[float]]] | None = None
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                vertex INTEGER PRIMARY KEY,
                source_id TEXT UNIQUE NOT NULL,
                source_type TEXT NOT NULL,
                path TEXT NOT NULL,
                title TEXT NOT NULL,
                body TEXT NOT NULL,
                timestamp INTEGER NOT NULL,
                authority INTEGER NOT NULL
            )
            """
        )
        self._conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(
                source_id,
                title,
                body,
                tokenize = 'porter'
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                vertex INTEGER PRIMARY KEY,
                document_vertex INTEGER NOT NULL,
                source_id TEXT NOT NULL,
                ord INTEGER NOT NULL,
                text TEXT NOT NULL
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS vectors (
                chunk_vertex INTEGER PRIMARY KEY,
                dim INTEGER NOT NULL,
                data BLOB NOT NULL
            )
            """
        )
        self._conn.commit()

    @classmethod
    def open(cls, path: Path) -> LocalCatalog:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA temp_store=MEMORY")
        return cls(conn)

    def begin_bulk(self) -> None:
        with self._lock:
            self._autocommit = False

    def flush(self) -> None:
        with self._lock:
            self._conn.commit()
            self._autocommit = True

    def _maybe_commit(self) -> None:
        if self._autocommit:
            self._conn.commit()

    def upsert_document(
        self,
        vertex: int,
        source_id: str,
        source_type: str,
        path: str,
        title: str,
        body: str,
        timestamp: int,
        authority: int,
    ) -> None:
        with self._lock:
            existing = self._conn.execute(
                "SELECT source_id FROM documents WHERE vertex = ?",
                (vertex,),
            ).fetchone()
            self._conn.execute(
                """
                INSERT INTO documents(vertex, source_id, source_type, path, title, body, timestamp, authority)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(vertex) DO UPDATE SET
                    source_id = excluded.source_id,
                    source_type = excluded.source_type,
                    path = excluded.path,
                    title = excluded.title,
                    body = excluded.body,
                    timestamp = excluded.timestamp,
                    authority = excluded.authority
                """,
                (vertex, source_id, source_type, path, title, body, timestamp, authority),
            )
            if existing is not None:
                self._conn.execute(
                    "DELETE FROM docs_fts WHERE source_id = ?",
                    (str(existing["source_id"]),),
                )
            self._conn.execute(
                "INSERT INTO docs_fts(source_id, title, body) VALUES (?, ?, ?)",
                (source_id, title, body),
            )
            self._maybe_commit()

    def upsert_chunk(
        self,
        vertex: int,
        document_vertex: int,
        source_id: str,
        ord: int,
        text: str,
        vector: Sequence[float],
    ) -> None:
        with self._lock:
            self._dense_cache = None
            self._conn.execute(
                """
                INSERT INTO chunks(vertex, document_vertex, source_id, ord, text)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(vertex) DO UPDATE SET
                    document_vertex = excluded.document_vertex,
                    source_id = excluded.source_id,
                    ord = excluded.ord,
                    text = excluded.text
                """,
                (vertex, document_vertex, source_id, ord, text),
            )
            self._conn.execute(
                """
                INSERT INTO vectors(chunk_vertex, dim, data)
                VALUES (?, ?, ?)
                ON CONFLICT(chunk_vertex) DO UPDATE SET dim = excluded.dim, data = excluded.data
                """,
                (vertex, len(vector), _blob(vector)),
            )
            self._maybe_commit()

    def document_text(self, source_id: str) -> tuple[str, str]:
        with self._lock:
            row = self._conn.execute(
                "SELECT title, body FROM documents WHERE source_id = ?",
                (source_id,),
            ).fetchone()
        if row is None:
            return "", ""
        return str(row["title"]), str(row["body"])

    def document_hit(self, source_id: str) -> DocHit | None:
        with self._lock:
            return self._document_hit_unlocked(source_id)

    def _document_hit_unlocked(self, source_id: str) -> DocHit | None:
        row = self._conn.execute(
            """
            SELECT vertex, source_id, source_type, title, timestamp, authority, body
            FROM documents WHERE source_id = ?
            """,
            (source_id,),
        ).fetchone()
        if row is None:
            return None
        return DocHit(
            vertex=int(row["vertex"]),
            source_id=str(row["source_id"]),
            title=str(row["title"]),
            source_type=str(row["source_type"]),
            timestamp=int(row["timestamp"]),
            authority=int(row["authority"]),
            text=f"{row['title']}\n\n{row['body']}",
        )

    def search_bm25(self, query: str, limit: int = BM25_TOP_K) -> list[DocHit]:
        if not query.strip():
            return []
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT documents.vertex AS vertex,
                       documents.source_id AS source_id,
                       documents.source_type AS source_type,
                       documents.title AS title,
                       documents.timestamp AS timestamp,
                       documents.authority AS authority,
                       documents.body AS body,
                       bm25(docs_fts) AS rank
                FROM docs_fts
                JOIN documents ON documents.source_id = docs_fts.source_id
                WHERE docs_fts MATCH ?
                ORDER BY rank
                LIMIT ?
                """,
                (query, limit),
            ).fetchall()
        hits: list[DocHit] = []
        for row in rows:
            rank = float(row["rank"])
            hits.append(
                DocHit(
                    vertex=int(row["vertex"]),
                    source_id=str(row["source_id"]),
                    title=str(row["title"]),
                    source_type=str(row["source_type"]),
                    timestamp=int(row["timestamp"]),
                    authority=int(row["authority"]),
                    text=f"{row['title']}\n\n{row['body']}",
                    score=-rank,
                    wave="bm25",
                )
            )
        return hits

    def _dense_rows(self) -> list[tuple[str, str, list[float]]]:
        if self._dense_cache is None:
            rows = self._conn.execute(
                """
                SELECT chunks.source_id AS source_id,
                       chunks.text AS text,
                       vectors.data AS data
                FROM vectors
                JOIN chunks ON chunks.vertex = vectors.chunk_vertex
                """
            ).fetchall()
            self._dense_cache = [
                (str(row["source_id"]), str(row["text"]), _unblob(row["data"])) for row in rows
            ]
        return self._dense_cache

    def search_dense(
        self,
        query_vector: Sequence[float],
        limit: int = DENSE_TOP_K,
    ) -> list[DocHit]:
        with self._lock:
            cached = self._dense_rows()
        scored: list[tuple[float, str, str]] = []
        for source_id, text, vector in cached:
            scored.append((_cosine(query_vector, vector), source_id, text))
        scored.sort(key=lambda item: item[0], reverse=True)
        hits: list[DocHit] = []
        seen: set[str] = set()
        with self._lock:
            for score, source_id, text in scored:
                if source_id in seen:
                    continue
                seen.add(source_id)
                base = self._document_hit_unlocked(source_id)
                if base is None:
                    continue
                hits.append(
                    DocHit(
                        vertex=base.vertex,
                        source_id=base.source_id,
                        title=base.title,
                        source_type=base.source_type,
                        timestamp=base.timestamp,
                        authority=base.authority,
                        text=text or base.text,
                        score=score,
                        wave="dense",
                    )
                )
                if len(hits) >= limit:
                    break
        return hits

    def close(self) -> None:
        with self._lock:
            self._conn.commit()
            self._conn.close()


class LanceVectorStore:
    """Optional LanceDB backend. Falls back is handled by the caller."""

    def __init__(self, path: Path, embedder: Embedder) -> None:
        self._path = path
        self._embedder = embedder
        self._table = None

    def _ensure(self) -> None:
        if self._table is not None:
            return
        if lancedb is None:
            raise RuntimeError("lancedb is not installed; pip install 'enterpriserag[vectors]'")
        self._path.mkdir(parents=True, exist_ok=True)
        db = lancedb.connect(self._path)
        if "chunks" in db.table_names():
            self._table = db.open_table("chunks")
            return
        self._table = db.create_table(
            "chunks",
            data=[{"source_id": "_seed", "text": "", "vector": self._embedder.embed([""])[0]}],
        )

    def add(self, source_id: str, text: str, vector: Sequence[float]) -> None:
        self._ensure()
        assert self._table is not None
        self._table.add([{"source_id": source_id, "text": text, "vector": list(vector)}])

    def search(self, query: str, limit: int = DENSE_TOP_K) -> list[tuple[str, str, float]]:
        self._ensure()
        assert self._table is not None
        vector = self._embedder.embed([query])[0]
        rows = self._table.search(vector).limit(limit).to_list()
        hits: list[tuple[str, str, float]] = []
        for row in rows:
            hits.append(
                (
                    str(row.get("source_id", "")),
                    str(row.get("text", "")),
                    float(row.get("_distance", 0.0)),
                )
            )
        return hits
