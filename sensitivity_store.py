from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator
import json
import sqlite3

from sensitivity_common import utc_now

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=FULL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS study (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    study_id TEXT NOT NULL,
    name TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    config_json TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    engine_hash TEXT NOT NULL,
    error TEXT
);

CREATE TABLE IF NOT EXISTS evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    method TEXT NOT NULL,
    sample_key TEXT NOT NULL,
    strategy TEXT NOT NULL,
    severity TEXT NOT NULL,
    climate TEXT NOT NULL,
    seed INTEGER NOT NULL,
    mode TEXT NOT NULL DEFAULT 'standard',
    parameters_json TEXT NOT NULL,
    meta_json TEXT NOT NULL,
    cache_key TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    attempts INTEGER NOT NULL DEFAULT 0,
    worker_id TEXT,
    started_at TEXT,
    completed_at TEXT,
    output_json TEXT,
    error TEXT,
    UNIQUE(method, sample_key)
);

CREATE INDEX IF NOT EXISTS idx_eval_status ON evaluations(status, id);
CREATE INDEX IF NOT EXISTS idx_eval_method ON evaluations(method, status);
CREATE INDEX IF NOT EXISTS idx_eval_cache_key ON evaluations(cache_key);

CREATE TABLE IF NOT EXISTS result_cache (
    cache_key TEXT PRIMARY KEY,
    output_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    level TEXT NOT NULL,
    message TEXT NOT NULL,
    data_json TEXT
);
"""


class StudyStore:
    def __init__(self, study_dir: str | Path):
        self.study_dir = Path(study_dir)
        self.db_path = self.study_dir / "study.sqlite3"

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=60.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=60000")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=FULL")
        return conn

    def initialize(self) -> None:
        self.study_dir.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript(SCHEMA)

    def create_study(self, *, study_id: str, name: str, config: dict[str, Any], config_hash: str, engine_hash: str) -> None:
        now = utc_now()
        with self.connect() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO study
                (id, study_id, name, status, created_at, updated_at, config_json, config_hash, engine_hash, error)
                VALUES (1, ?, ?, 'planned', COALESCE((SELECT created_at FROM study WHERE id=1), ?), ?, ?, ?, ?, NULL)""",
                (study_id, name, now, now, json.dumps(config, ensure_ascii=False), config_hash, engine_hash),
            )

    def get_study(self) -> dict[str, Any]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM study WHERE id=1").fetchone()
        return dict(row) if row else {}

    def set_study_status(self, status: str, error: str | None = None) -> None:
        with self.connect() as conn:
            conn.execute("UPDATE study SET status=?, updated_at=?, error=? WHERE id=1", (status, utc_now(), error))

    def insert_evaluations(self, rows: list[dict[str, Any]]) -> int:
        if not rows:
            return 0
        sql = """INSERT OR IGNORE INTO evaluations
        (method, sample_key, strategy, severity, climate, seed, mode, parameters_json, meta_json, cache_key, status)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending')"""
        values = [
            (
                r["method"], r["sample_key"], r["strategy"], r["severity"], r["climate"], int(r["seed"]),
                r.get("mode", "standard"), json.dumps(r.get("parameters", {}), sort_keys=True),
                json.dumps(r.get("meta", {}), sort_keys=True), r["cache_key"],
            )
            for r in rows
        ]
        with self.connect() as conn:
            before = conn.total_changes
            conn.executemany(sql, values)
            return conn.total_changes - before

    def event(self, message: str, level: str = "INFO", data: dict[str, Any] | None = None) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO events(created_at, level, message, data_json) VALUES (?, ?, ?, ?)",
                (utc_now(), level, message, json.dumps(data, default=str) if data is not None else None),
            )

    def reset_stale(self, stale_minutes: int = 120) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                """UPDATE evaluations
                SET status='pending', worker_id=NULL, started_at=NULL,
                    error=COALESCE(error || '\n', '') || 'Recovered stale running evaluation.'
                WHERE status='running' AND datetime(started_at) < datetime('now', ?)""",
                (f"-{int(stale_minutes)} minutes",),
            )
            return cur.rowcount

    def reset_all_running(self, reason: str = "Worker process exited before committing a result.") -> int:
        with self.connect() as conn:
            cur = conn.execute(
                """UPDATE evaluations SET status='pending', worker_id=NULL, started_at=NULL,
                error=COALESCE(error || '\n', '') || ? WHERE status='running'""",
                (reason,),
            )
            return cur.rowcount

    def claim_next(self, worker_id: str, max_attempts: int = 3) -> dict[str, Any] | None:
        conn = self.connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """SELECT * FROM evaluations
                WHERE status IN ('pending','failed') AND attempts < ?
                ORDER BY CASE status WHEN 'pending' THEN 0 ELSE 1 END, id
                LIMIT 1""",
                (int(max_attempts),),
            ).fetchone()
            if row is None:
                conn.commit()
                return None
            cur = conn.execute(
                """UPDATE evaluations SET status='running', attempts=attempts+1,
                worker_id=?, started_at=?, error=NULL WHERE id=? AND status IN ('pending','failed')""",
                (worker_id, utc_now(), int(row["id"])),
            )
            if cur.rowcount != 1:
                conn.rollback()
                return None
            conn.commit()
            return dict(conn.execute("SELECT * FROM evaluations WHERE id=?", (int(row["id"]),)).fetchone())
        finally:
            conn.close()

    def complete(self, evaluation_id: int, output: dict[str, Any], *, cached: bool = False) -> None:
        with self.connect() as conn:
            conn.execute(
                """UPDATE evaluations SET status='completed', completed_at=?, output_json=?,
                worker_id=NULL, error=? WHERE id=?""",
                (utc_now(), json.dumps(output, sort_keys=True, default=str), "reused cached result" if cached else None, int(evaluation_id)),
            )

    def fail(self, evaluation_id: int, error: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE evaluations SET status='failed', completed_at=?, worker_id=NULL, error=? WHERE id=?",
                (utc_now(), str(error)[-12000:], int(evaluation_id)),
            )

    def cache_get(self, cache_key: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT output_json FROM result_cache WHERE cache_key=?", (cache_key,)).fetchone()
        if not row:
            return None
        try:
            return json.loads(row["output_json"])
        except Exception:
            return None

    def cache_put(self, cache_key: str, output: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO result_cache(cache_key, output_json, created_at) VALUES (?, ?, ?)",
                (cache_key, json.dumps(output, sort_keys=True, default=str), utc_now()),
            )

    def counts(self) -> dict[str, int]:
        result = {"pending": 0, "running": 0, "completed": 0, "failed": 0, "total": 0}
        with self.connect() as conn:
            for row in conn.execute("SELECT status, COUNT(*) AS n FROM evaluations GROUP BY status"):
                result[row["status"]] = int(row["n"])
        result["total"] = sum(result[k] for k in ["pending", "running", "completed", "failed"])
        return result

    def method_counts(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT method, status, COUNT(*) AS n FROM evaluations GROUP BY method, status ORDER BY method, status"
            ).fetchall()
        return [dict(r) for r in rows]

    def evaluations(self, status: str | None = None) -> list[dict[str, Any]]:
        with self.connect() as conn:
            if status:
                rows = conn.execute("SELECT * FROM evaluations WHERE status=? ORDER BY id", (status,)).fetchall()
            else:
                rows = conn.execute("SELECT * FROM evaluations ORDER BY id").fetchall()
        return [dict(r) for r in rows]

    def events(self, limit: int = 200) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
        return [dict(r) for r in rows]
