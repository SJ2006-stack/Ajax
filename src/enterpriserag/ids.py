from __future__ import annotations

import sqlite3
from pathlib import Path


class IdAllocator:
    """Sequential integer ids, never reused. HydraDB node identity is u64."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS id_map (
                kind TEXT NOT NULL,
                external_key TEXT NOT NULL,
                vertex INTEGER NOT NULL UNIQUE,
                PRIMARY KEY (kind, external_key)
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS id_meta (
                key TEXT PRIMARY KEY,
                value INTEGER NOT NULL
            )
            """
        )
        self._conn.execute(
            "INSERT OR IGNORE INTO id_meta(key, value) VALUES ('next_vertex', 1)"
        )
        self._conn.commit()

    @classmethod
    def open(cls, path: Path) -> IdAllocator:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return cls(conn)

    def get(self, kind: str, external_key: str) -> int | None:
        row = self._conn.execute(
            "SELECT vertex FROM id_map WHERE kind = ? AND external_key = ?",
            (kind, external_key),
        ).fetchone()
        if row is None:
            return None
        return int(row["vertex"])

    def get_or_create(self, kind: str, external_key: str) -> int:
        existing = self.get(kind, external_key)
        if existing is not None:
            return existing
        cur = self._conn.execute("SELECT value FROM id_meta WHERE key = 'next_vertex'")
        nxt = int(cur.fetchone()["value"])
        self._conn.execute(
            "INSERT INTO id_map(kind, external_key, vertex) VALUES (?, ?, ?)",
            (kind, external_key, nxt),
        )
        self._conn.execute(
            "UPDATE id_meta SET value = ? WHERE key = 'next_vertex'",
            (nxt + 1,),
        )
        self._conn.commit()
        return nxt

    def lookup_key(self, kind: str, vertex: int) -> str | None:
        row = self._conn.execute(
            "SELECT external_key FROM id_map WHERE kind = ? AND vertex = ?",
            (kind, vertex),
        ).fetchone()
        if row is None:
            return None
        return str(row["external_key"])

    def close(self) -> None:
        self._conn.close()
