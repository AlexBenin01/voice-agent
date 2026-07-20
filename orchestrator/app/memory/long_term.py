"""Long Session: memoria persistente per `session_id` (summary + fatti) su SQLite.

Solo stdlib (`sqlite3`): zero infrastruttura, testabile in CI con `:memory:`.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class SessionContext:
    session_id: str
    summary: str = ""
    facts: dict[str, str] = field(default_factory=dict)


class LongTermMemory:
    """Riassunto corrente + fatti strutturati persistiti per sessione/chiamante."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                summary    TEXT NOT NULL DEFAULT '',
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS facts (
                session_id TEXT NOT NULL,
                key        TEXT NOT NULL,
                value      TEXT NOT NULL,
                PRIMARY KEY (session_id, key)
            );
            """
        )
        self._conn.commit()

    def save_summary(self, session_id: str, summary: str) -> None:
        self._conn.execute(
            "INSERT INTO sessions (session_id, summary) VALUES (?, ?) "
            "ON CONFLICT(session_id) DO UPDATE SET "
            "summary = excluded.summary, updated_at = CURRENT_TIMESTAMP",
            (session_id, summary),
        )
        self._conn.commit()

    def get_summary(self, session_id: str) -> str:
        row = self._conn.execute(
            "SELECT summary FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        return row["summary"] if row else ""

    def upsert_fact(self, session_id: str, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT INTO facts (session_id, key, value) VALUES (?, ?, ?) "
            "ON CONFLICT(session_id, key) DO UPDATE SET value = excluded.value",
            (session_id, key, value),
        )
        self._conn.commit()

    def get_facts(self, session_id: str) -> dict[str, str]:
        rows = self._conn.execute(
            "SELECT key, value FROM facts WHERE session_id = ? ORDER BY key", (session_id,)
        ).fetchall()
        return {r["key"]: r["value"] for r in rows}

    def load(self, session_id: str) -> SessionContext:
        return SessionContext(
            session_id=session_id,
            summary=self.get_summary(session_id),
            facts=self.get_facts(session_id),
        )

    def close(self) -> None:
        self._conn.close()
