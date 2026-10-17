"""SQLite-backed repository for development and single-host lab use.

Production cluster leases should use PostgreSQL (spec 6.3); the interface is kept narrow so a
Postgres implementation can be substituted. Raw evidence lives in the append-only artifact store.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from typing import Any, Optional

from ..util import utcnow

SCHEMA = """
CREATE TABLE IF NOT EXISTS episodes (
  episode_id TEXT PRIMARY KEY, case_id TEXT NOT NULL, split TEXT, policy_id TEXT, policy_name TEXT,
  state TEXT NOT NULL, lease_id TEXT, public_task TEXT, execution_mode TEXT, terminal_reason TEXT,
  run_manifest TEXT, created_at TEXT, updated_at TEXT);
CREATE TABLE IF NOT EXISTS episode_events (
  episode_id TEXT NOT NULL, seq INTEGER NOT NULL, kind TEXT NOT NULL, actor TEXT NOT NULL, ts TEXT NOT NULL,
  payload TEXT, PRIMARY KEY (episode_id, seq));
CREATE TABLE IF NOT EXISTS leases (
  resource_key TEXT PRIMARY KEY, lease_id TEXT NOT NULL, owner TEXT NOT NULL, fencing_token INTEGER NOT NULL,
  expires_at REAL NOT NULL, status TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS fencing (id INTEGER PRIMARY KEY CHECK (id = 1), last INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS tool_calls (
  call_id TEXT PRIMARY KEY, episode_id TEXT, tool TEXT, args TEXT, started_at TEXT, ended_at TEXT,
  ok INTEGER, status TEXT, result TEXT);
CREATE TABLE IF NOT EXISTS actions (
  action_id TEXT PRIMARY KEY, episode_id TEXT NOT NULL, idempotency_key TEXT NOT NULL, tool TEXT, resource_ref TEXT,
  resource_uid TEXT, precondition TEXT, request TEXT, before_ref TEXT, after_ref TEXT, state TEXT NOT NULL,
  result TEXT, created_at TEXT, updated_at TEXT, UNIQUE (episode_id, idempotency_key));
CREATE TABLE IF NOT EXISTS evidence (
  evidence_id TEXT PRIMARY KEY, episode_id TEXT NOT NULL, producer TEXT, kind TEXT, captured_at TEXT,
  resource_uid TEXT, artifact_uri TEXT, sha256 TEXT, summary TEXT, visibility TEXT);
CREATE TABLE IF NOT EXISTS verdicts (
  episode_id TEXT PRIMARY KEY, verdict TEXT NOT NULL, sealed_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS policies (
  policy_id TEXT PRIMARY KEY, name TEXT UNIQUE, manifest TEXT, status TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS policy_pointer (id INTEGER PRIMARY KEY CHECK (id = 1), policy_id TEXT, history TEXT);
CREATE TABLE IF NOT EXISTS evaluation_runs (run_id TEXT PRIMARY KEY, manifest TEXT, report_ref TEXT, created_at TEXT);
"""


class SealedError(Exception):
    pass


class Repo:
    def __init__(self, path: str):
        if path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path = path
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL") if path != ":memory:" else None
        self.conn.executescript(SCHEMA)
        self.conn.execute("INSERT OR IGNORE INTO fencing (id, last) VALUES (1, 0)")

    # ---- generic
    def q(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return list(self.conn.execute(sql, args))

    def x(self, sql: str, args: tuple = ()) -> None:
        with self._lock:
            self.conn.execute(sql, args)

    def tx(self):
        return _Tx(self)

    # ---- episodes
    def create_episode(self, episode_id: str, case_id: str, split: str, policy_id: str, policy_name: str,
                       execution_mode: str, run_manifest: dict) -> None:
        now = utcnow()
        self.x("INSERT INTO episodes (episode_id, case_id, split, policy_id, policy_name, state, execution_mode,"
               " run_manifest, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
               (episode_id, case_id, split, policy_id, policy_name, "CREATED", execution_mode,
                json.dumps(run_manifest), now, now))

    def set_state(self, episode_id: str, state: str, terminal_reason: Optional[str] = None) -> None:
        self.x("UPDATE episodes SET state=?, terminal_reason=COALESCE(?, terminal_reason), updated_at=? WHERE episode_id=?",
               (state, terminal_reason, utcnow(), episode_id))

    def episode(self, episode_id: str) -> Optional[dict]:
        r = self.q("SELECT * FROM episodes WHERE episode_id=?", (episode_id,))
        return dict(r[0]) if r else None

    def episodes(self, limit: int = 100, offset: int = 0) -> list[dict]:
        return [dict(r) for r in self.q("SELECT * FROM episodes ORDER BY created_at DESC LIMIT ? OFFSET ?", (limit, offset))]

    # ---- events (append-only)
    def append_event(self, episode_id: str, kind: str, actor: str, payload: Any) -> int:
        with self._lock:
            cur = self.conn.execute("SELECT COALESCE(MAX(seq), 0) FROM episode_events WHERE episode_id=?", (episode_id,))
            seq = cur.fetchone()[0] + 1
            self.conn.execute("INSERT INTO episode_events VALUES (?,?,?,?,?,?)",
                              (episode_id, seq, kind, actor, utcnow(), json.dumps(payload, default=str)))
            return seq

    def events(self, episode_id: str, after_seq: int = 0, limit: int = 1000) -> list[dict]:
        rows = self.q("SELECT * FROM episode_events WHERE episode_id=? AND seq>? ORDER BY seq LIMIT ?",
                      (episode_id, after_seq, limit))
        out = []
        for r in rows:
            d = dict(r)
            d["payload"] = json.loads(d["payload"]) if d["payload"] else None
            out.append(d)
        return out

    # ---- evidence
    def add_evidence(self, ev: dict) -> None:
        if self.sealed(ev["episode_id"]):
            raise SealedError("episode sealed; evidence is immutable")
        self.x("INSERT INTO evidence VALUES (?,?,?,?,?,?,?,?,?,?)",
               (ev["evidence_id"], ev["episode_id"], ev["producer"], ev["kind"], ev["captured_at"],
                ev.get("resource_uid"), ev["artifact_uri"], ev["sha256"], json.dumps(ev.get("summary", {})),
                ev.get("visibility", "policy")))

    def evidence(self, evidence_id: str) -> Optional[dict]:
        r = self.q("SELECT * FROM evidence WHERE evidence_id=?", (evidence_id,))
        return dict(r[0]) if r else None

    def evidence_for(self, episode_id: str) -> list[dict]:
        return [dict(r) for r in self.q("SELECT * FROM evidence WHERE episode_id=? ORDER BY captured_at", (episode_id,))]

    # ---- verdicts
    def sealed(self, episode_id: str) -> bool:
        return bool(self.q("SELECT 1 FROM verdicts WHERE episode_id=?", (episode_id,)))

    def seal_verdict(self, episode_id: str, verdict: dict) -> dict:
        """Atomic + idempotent: the first seal wins; later calls return the stored verdict."""
        with self._lock:
            existing = self.q("SELECT verdict FROM verdicts WHERE episode_id=?", (episode_id,))
            if existing:
                return json.loads(existing[0]["verdict"])
            self.conn.execute("INSERT INTO verdicts VALUES (?,?,?)", (episode_id, json.dumps(verdict), utcnow()))
            self.conn.execute("UPDATE episodes SET state='SEALED', updated_at=? WHERE episode_id=?", (utcnow(), episode_id))
            return verdict

    def verdict(self, episode_id: str) -> Optional[dict]:
        r = self.q("SELECT verdict FROM verdicts WHERE episode_id=?", (episode_id,))
        return json.loads(r[0]["verdict"]) if r else None

    # ---- tool calls
    def record_tool_call(self, call_id: str, episode_id: str, tool: str, args: Any, started: str, ended: str,
                         ok: bool, status: str, result: Any) -> None:
        self.x("INSERT OR REPLACE INTO tool_calls VALUES (?,?,?,?,?,?,?,?,?)",
               (call_id, episode_id, tool, json.dumps(args, default=str), started, ended, int(ok), status,
                json.dumps(result, default=str)))

    def tool_calls(self, episode_id: str) -> list[dict]:
        return [dict(r) for r in self.q("SELECT * FROM tool_calls WHERE episode_id=? ORDER BY started_at", (episode_id,))]


class _Tx:
    def __init__(self, repo: Repo):
        self.repo = repo

    def __enter__(self):
        self.repo._lock.acquire()
        self.repo.conn.execute("BEGIN IMMEDIATE")
        return self.repo.conn

    def __exit__(self, et, ev, tb):
        try:
            self.repo.conn.execute("ROLLBACK" if et else "COMMIT")
        finally:
            self.repo._lock.release()
        return False
