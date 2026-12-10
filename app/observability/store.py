"""SQLite persistence of finished turns. Never touches the event loop's time: all SQL runs on ONE worker thread,
rows reach it through a bounded queue, and every failure is contained (a broken database must never break a call)."""
import asyncio
import contextlib
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from app.utils.logging import get_logger

log = get_logger("metrics.store")

SCHEMA = """
CREATE TABLE IF NOT EXISTS turn_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    turn_id TEXT NOT NULL,
    generation_id INTEGER,
    started_at TEXT,
    completed_at TEXT,
    status TEXT NOT NULL,
    interrupted INTEGER NOT NULL DEFAULT 0,
    stt_latency_ms REAL,
    llm_first_token_ms REAL,
    tts_first_audio_ms REAL,
    playback_latency_ms REAL,
    end_of_speech_to_first_audio_ms REAL,
    total_latency_ms REAL,
    barge_in_stop_ms REAL,
    barge_in_cancel_ms REAL,
    error_type TEXT,
    created_at REAL NOT NULL,
    UNIQUE (session_id, turn_id)
);
CREATE INDEX IF NOT EXISTS idx_turn_session ON turn_metrics (session_id);
CREATE INDEX IF NOT EXISTS idx_turn_turn ON turn_metrics (turn_id);
CREATE INDEX IF NOT EXISTS idx_turn_created ON turn_metrics (created_at);
"""
COLUMNS = ("session_id", "turn_id", "generation_id", "started_at", "completed_at", "status", "interrupted",
           "stt_latency_ms", "llm_first_token_ms", "tts_first_audio_ms", "playback_latency_ms",
           "end_of_speech_to_first_audio_ms", "total_latency_ms", "barge_in_stop_ms", "barge_in_cancel_ms",
           "error_type", "created_at")
INSERT = f"INSERT OR IGNORE INTO turn_metrics ({', '.join(COLUMNS)}) VALUES ({', '.join('?' * len(COLUMNS))})"
PURGE_EVERY_S = 3600


def row_from_record(rec: dict) -> tuple:
    """Flatten a finished-turn record (see MetricsHub.record_turn) into the table's column order. No audio, no text."""
    m = rec["metrics"]
    return (
        rec["session_id"], rec["turn_id"], rec["generation_id"], rec.get("started_at"), rec.get("completed_at"),
        rec["status"], 1 if rec.get("interrupted") else 0,
        m.get("stt_final_ms"), m.get("llm_first_token_ms"), m.get("tts_first_audio_ms"), m.get("browser_playback_ms"),
        m.get("end_of_speech_to_first_audio_ms"), m.get("total_turn_ms"),
        m.get("barge_in_to_playback_stopped_ms"), m.get("barge_in_to_cancel_done_ms"),
        rec.get("error_type"), time.time(),
    )


class TurnStore:
    def __init__(self, path: str, retention_days: float = 30, queue_max: int = 1000,
                 on_drop: Callable[[], None] | None = None) -> None:
        self.path, self.retention_days, self.queue_max, self.on_drop = path, retention_days, queue_max, on_drop
        self.ready = False
        self.written = 0
        self.errors = 0
        self._conn: sqlite3.Connection | None = None
        self._pool: ThreadPoolExecutor | None = None
        self._q: asyncio.Queue | None = None
        self._task: asyncio.Task | None = None
        self._last_purge = 0.0

    async def _run(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(self._pool, fn, *args)

    # ---- thread-side (only ever called on the worker thread) ----
    def _open(self) -> None:
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False, timeout=5.0)
        if self.path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    def _insert_many(self, rows: list[tuple]) -> int:
        with self._conn:  # one transaction per batch
            before = self._conn.total_changes
            self._conn.executemany(INSERT, rows)
            return self._conn.total_changes - before  # duplicates are ignored, not counted

    def _purge(self, cutoff: float) -> int:
        with self._conn:
            cur = self._conn.execute("DELETE FROM turn_metrics WHERE created_at < ?", (cutoff,))
            return cur.rowcount

    def _query(self, limit: int, status: str | None) -> list[dict]:
        sql = "SELECT * FROM turn_metrics" + (" WHERE status = ?" if status else "") + " ORDER BY id DESC LIMIT ?"
        cur = self._conn.execute(sql, ((status, limit) if status else (limit,)))
        names = [d[0] for d in cur.description]
        return [dict(zip(names, r)) for r in cur.fetchall()]

    def _close(self) -> None:
        if self._conn is not None:
            with contextlib.suppress(Exception):
                self._conn.close()

    # ---- loop-side ----
    async def start(self) -> bool:
        if self.ready:
            return True
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="metrics-db")
        try:
            await self._run(self._open)
        except Exception as e:
            log.warning("metrics_db_unavailable", extra={"path": self.path, "error": type(e).__name__})
            self._pool.shutdown(wait=False)
            return False  # metrics still work in memory; only persistence is off
        self._q = asyncio.Queue(self.queue_max)
        self.ready = True
        self._task = asyncio.get_running_loop().create_task(self._writer(), name="metrics-db-writer")
        await self.purge()
        return True

    def enqueue(self, row: tuple) -> bool:
        """Never blocks. False if persistence is off or the queue is full (the row is dropped and counted)."""
        if not self.ready or self._q is None:
            return False
        try:
            self._q.put_nowait(row)
            return True
        except asyncio.QueueFull:
            if self.on_drop:
                self.on_drop()
            return False

    async def _writer(self) -> None:
        while True:
            batch = [await self._q.get()]
            while len(batch) < 50 and not self._q.empty():
                batch.append(self._q.get_nowait())
            await self._write(batch)
            if time.monotonic() - self._last_purge > PURGE_EVERY_S:
                await self.purge()

    async def _write(self, batch: list[tuple]) -> None:
        try:
            self.written += await self._run(self._insert_many, batch)
        except Exception as e:  # locked / disk full / corrupt: log, count, carry on
            self.errors += 1
            log.warning("metrics_db_write_failed", extra={"error": type(e).__name__, "rows": len(batch)})

    async def purge(self) -> int:
        self._last_purge = time.monotonic()
        if not self.ready or self.retention_days <= 0:
            return 0
        try:
            n = await self._run(self._purge, time.time() - self.retention_days * 86400)
            if n:
                log.info("metrics_db_purged", extra={"rows": n})
            return n
        except Exception as e:
            log.warning("metrics_db_purge_failed", extra={"error": type(e).__name__})
            return 0

    async def recent(self, limit: int = 20, status: str | None = None) -> list[dict]:
        if not self.ready:
            return []
        try:
            return await self._run(self._query, limit, status)
        except Exception as e:
            log.warning("metrics_db_query_failed", extra={"error": type(e).__name__})
            return []

    async def close(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
        if self.ready and self._q is not None:  # flush what is still queued
            rest = []
            while not self._q.empty():
                rest.append(self._q.get_nowait())
            if rest:
                await self._write(rest)
        self.ready = False
        if self._pool is not None:
            with contextlib.suppress(Exception):
                await self._run(self._close)
            self._pool.shutdown(wait=True)
