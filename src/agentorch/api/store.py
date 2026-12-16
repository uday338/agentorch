"""Persistence: runs and their events in SQLite, so nothing is lost when the server restarts.

    runs     one row per run: status, result, token usage, the whole conversation (JSON)
    events   every step of every run, numbered 1, 2, 3, ... per run

The event numbers are what make streaming reliable: a browser that loses its connection
reconnects with "I have seen up to event 41" (the Last-Event-ID header) and gets 42 onwards.
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import aiosqlite

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id         TEXT PRIMARY KEY,
    status     TEXT NOT NULL,
    task       TEXT NOT NULL,
    stop       TEXT,
    result     TEXT,
    error      TEXT,
    usage      TEXT NOT NULL DEFAULT '{}',
    messages   TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    run_id     TEXT NOT NULL REFERENCES runs(id),
    seq        INTEGER NOT NULL,
    type       TEXT NOT NULL,
    data       TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (run_id, seq)
);
"""

JSON_FIELDS = ("usage", "messages")
RUN_FIELDS = {"status", "stop", "result", "error", "usage", "messages"}


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class RunStore:
    def __init__(self, path: Path | str):
        self.path = path
        self._db: aiosqlite.Connection | None = None

    @property
    def db(self) -> aiosqlite.Connection:
        if self._db is None:
            raise RuntimeError("RunStore.open() was not called")
        return self._db

    async def open(self) -> None:
        if str(self.path) != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(str(self.path))
        self._db.row_factory = aiosqlite.Row
        await self._db.executescript(SCHEMA)
        await self._db.commit()

    async def close(self) -> None:
        if self._db is not None:
            await self._db.close()
            self._db = None

    # ---------- runs ----------

    async def create_run(self, run_id: str, task: str) -> None:
        stamp = now()
        await self.db.execute(
            "INSERT INTO runs (id, status, task, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (run_id, "running", task, stamp, stamp),
        )
        await self.db.commit()

    async def update_run(self, run_id: str, **fields: Any) -> None:
        unknown = set(fields) - RUN_FIELDS
        if unknown:  # column names can't be SQL parameters, so only known names get in
            raise ValueError(f"unknown run fields: {unknown}")
        values = {
            k: json.dumps(v, default=str) if k in JSON_FIELDS else v for k, v in fields.items()
        }
        assignments = ", ".join(f"{k} = ?" for k in values)
        await self.db.execute(
            f"UPDATE runs SET {assignments}, updated_at = ? WHERE id = ?",
            (*values.values(), now(), run_id),
        )
        await self.db.commit()

    @staticmethod
    def _run(row: aiosqlite.Row) -> dict[str, Any]:
        run = dict(row)
        for key in JSON_FIELDS:
            run[key] = json.loads(run[key])
        return run

    async def get_run(self, run_id: str) -> dict[str, Any] | None:
        async with self.db.execute("SELECT * FROM runs WHERE id = ?", (run_id,)) as cursor:
            row = await cursor.fetchone()
        return self._run(row) if row else None

    async def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        query = "SELECT * FROM runs ORDER BY created_at DESC, rowid DESC LIMIT ?"
        async with self.db.execute(query, (limit,)) as cursor:
            return [self._run(row) for row in await cursor.fetchall()]

    async def mark_interrupted(self) -> int:
        """At startup: runs that were 'running' when the server stopped will never finish."""
        cursor = await self.db.execute(
            "UPDATE runs SET status = 'interrupted', updated_at = ? "
            "WHERE status IN ('running', 'waiting_approval')",
            (now(),),
        )
        await self.db.commit()
        return cursor.rowcount

    # ---------- events ----------

    async def add_event(self, run_id: str, event_type: str, data: dict[str, Any]) -> int:
        # seq = this run's last number + 1, in the same statement (no gap, no duplicate)
        await self.db.execute(
            "INSERT INTO events (run_id, seq, type, data, created_at) "
            "SELECT ?, COALESCE(MAX(seq), 0) + 1, ?, ?, ? FROM events WHERE run_id = ?",
            (run_id, event_type, json.dumps(data, default=str), now(), run_id),
        )
        await self.db.commit()
        async with self.db.execute(
            "SELECT MAX(seq) FROM events WHERE run_id = ?", (run_id,)
        ) as cursor:  # fmt: skip
            row = await cursor.fetchone()
        return int(row[0])

    async def events_after(self, run_id: str, after: int = 0) -> list[dict[str, Any]]:
        async with self.db.execute(
            "SELECT seq, type, data FROM events WHERE run_id = ? AND seq > ? ORDER BY seq",
            (run_id, after),
        ) as cursor:
            rows = await cursor.fetchall()
        return [{"seq": r["seq"], "type": r["type"], "data": json.loads(r["data"])} for r in rows]
