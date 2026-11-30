"""SQLite time-series store with safe parameterized queries and transactions."""

import json
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self
from uuid import uuid4

import numpy as np
import pandas as pd

from .base import DBStore
from stratflow.utils.paths import resolve_home_path


def _timestamp(value) -> str:
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        raise ValueError("Timestamp cannot be null")
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return timestamp.isoformat()


def _records(data: pd.Series) -> list[tuple[str, float | None]]:
    if not isinstance(data, pd.Series) or not isinstance(data.index, pd.DatetimeIndex):
        raise TypeError("Database accepts Series with DatetimeIndex")
    if not data.index.is_unique:
        raise ValueError("Duplicate timestamps are not supported")
    values = pd.to_numeric(data, errors="raise").astype(float)
    if np.isinf(values.to_numpy()).any():
        raise ValueError("Infinite values are not allowed; use NaN for gaps")
    return [(_timestamp(ts), None if np.isnan(value) else float(value))
            for ts, value in values.items()]


from stratflow.utils.analyst import current_analyst


class SQLiteDBStore(DBStore):
    @contextmanager
    def atomic(self):
        if self.connection.in_transaction:
            yield
            return
        with self.connection:
            self.connection.execute("BEGIN IMMEDIATE")
            yield

    def __init__(self, path: str | Path = "data/stratflow.sqlite3"):
        self.path = resolve_home_path(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys=ON")
        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS series_values (
                series_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                value REAL,
                PRIMARY KEY (series_id, timestamp)
            );
            CREATE INDEX IF NOT EXISTS idx_series_values_timestamp
                ON series_values(timestamp);
            CREATE TABLE IF NOT EXISTS operations (
                operation_id TEXT PRIMARY KEY,
                series_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                created_at TEXT NOT NULL,
                details_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS market_fundamentals (
                ticker TEXT PRIMARY KEY,
                as_of TEXT NOT NULL,
                data_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS construction_runs (
                run_id TEXT PRIMARY KEY,
                asset TEXT NOT NULL,
                stage TEXT NOT NULL,
                state_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS construction_candidates (
                run_id TEXT NOT NULL REFERENCES construction_runs(run_id),
                source TEXT NOT NULL,
                series_id TEXT NOT NULL,
                score_series_id TEXT,
                quality_json TEXT NOT NULL,
                PRIMARY KEY (run_id, source)
            );
            CREATE TABLE IF NOT EXISTS construction_events (
                event_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL REFERENCES construction_runs(run_id),
                stage_from TEXT NOT NULL,
                stage_to TEXT NOT NULL,
                event TEXT NOT NULL,
                actor TEXT NOT NULL,
                created_at TEXT NOT NULL,
                details_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_construction_events_run
                ON construction_events(run_id, created_at);
            CREATE TABLE IF NOT EXISTS agent_runs (
                run_id TEXT PRIMARY KEY,
                workflow TEXT NOT NULL,
                status TEXT NOT NULL,
                request_json TEXT NOT NULL,
                summary TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS agent_events (
                event_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL REFERENCES agent_runs(run_id) ON DELETE CASCADE,
                agent_id TEXT NOT NULL,
                event TEXT NOT NULL,
                summary TEXT NOT NULL,
                details_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS agent_events_by_run ON agent_events(run_id, created_at);
            CREATE TABLE IF NOT EXISTS agent_artifacts (
                artifact_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL REFERENCES agent_runs(run_id) ON DELETE CASCADE,
                agent_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                file_path TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS agent_artifacts_by_run ON agent_artifacts(run_id);
            CREATE TABLE IF NOT EXISTS agent_approvals (
                gate_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL REFERENCES agent_runs(run_id) ON DELETE CASCADE,
                agent_id TEXT NOT NULL,
                reason TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('pending','approved','rejected')),
                details_json TEXT NOT NULL,
                actor TEXT,
                decision_reason TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                decided_at TEXT,
                UNIQUE(run_id, agent_id)
            );
            CREATE INDEX IF NOT EXISTS agent_approvals_by_run ON agent_approvals(run_id, status);
            CREATE TABLE IF NOT EXISTS agent_verifications (
                verification_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL REFERENCES agent_runs(run_id) ON DELETE CASCADE,
                status TEXT NOT NULL CHECK(status IN ('passed','warning','failed','rejected')),
                findings_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS agent_feedback (
                feedback_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL REFERENCES agent_runs(run_id) ON DELETE CASCADE,
                actor TEXT NOT NULL,
                decision TEXT NOT NULL CHECK(decision IN ('accepted','needs_revision','rejected')),
                comment TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS construction_reasoning (
                id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL REFERENCES construction_runs(run_id) ON DELETE CASCADE,
                stage TEXT NOT NULL,
                mode TEXT NOT NULL CHECK(mode IN ('deterministic','llm','rl')),
                agent TEXT NOT NULL,
                model TEXT NOT NULL,
                recommendation TEXT NOT NULL,
                explanation TEXT NOT NULL,
                evidence_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS construction_reasoning_by_run
                ON construction_reasoning(run_id, created_at);
            CREATE TABLE IF NOT EXISTS construction_lineage (
                run_id TEXT NOT NULL REFERENCES construction_runs(run_id),
                timestamp TEXT NOT NULL,
                source TEXT NOT NULL,
                PRIMARY KEY (run_id, timestamp)
            );
            CREATE TABLE IF NOT EXISTS construction_traces (
                trace_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL REFERENCES construction_runs(run_id) ON DELETE CASCADE,
                session_id TEXT NOT NULL,
                stage TEXT NOT NULL,
                events_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS construction_traces_run ON construction_traces(run_id,created_at);
            CREATE TABLE IF NOT EXISTS construction_analysts (
                username TEXT PRIMARY KEY
            );
            CREATE TABLE IF NOT EXISTS construction_run_context (
                run_id TEXT PRIMARY KEY REFERENCES construction_runs(run_id) ON DELETE CASCADE,
                analyst TEXT REFERENCES construction_analysts(username),
                previous_run_id TEXT REFERENCES construction_runs(run_id) ON DELETE SET NULL
            );
            CREATE VIEW IF NOT EXISTS construction_history AS
                SELECT r.run_id,r.asset,r.stage,r.created_at,r.updated_at,c.analyst,c.previous_run_id,
                  ROW_NUMBER() OVER (PARTITION BY r.asset,json_extract(r.state_json,'$.asset_class')
                                     ORDER BY r.created_at DESC,r.rowid DESC)=1 AS is_current
                FROM construction_runs r LEFT JOIN construction_run_context c USING(run_id);
            INSERT OR IGNORE INTO construction_run_context(run_id,previous_run_id)
                SELECT run_id,previous FROM (
                    SELECT run_id,LAG(run_id) OVER (
                        PARTITION BY asset,json_extract(state_json,'$.asset_class')
                        ORDER BY created_at,rowid) previous FROM construction_runs
                ) WHERE run_id NOT IN (SELECT run_id FROM construction_run_context);
        """)
        self.connection.commit()

    def insert_series(self, series_id: str, data: pd.Series, *, replace: bool = False) -> int:
        self._check_id(series_id)
        rows = [(series_id, time, value) for time, value in _records(data)]
        with self.atomic():
            if replace:
                self.connection.execute("DELETE FROM series_values WHERE series_id=?", (series_id,))
            self.connection.executemany(
                "INSERT INTO series_values(series_id, timestamp, value) VALUES(?,?,?)", rows
            )
        return len(rows)

    def upsert_series(self, series_id: str, data: pd.Series) -> int:
        self._check_id(series_id)
        rows = [(series_id, time, value) for time, value in _records(data)]
        with self.atomic():
            self.connection.executemany("""
                INSERT INTO series_values(series_id, timestamp, value) VALUES(?,?,?)
                ON CONFLICT(series_id, timestamp) DO UPDATE SET value=excluded.value
            """, rows)
        return len(rows)

    def select_series(self, series_id: str, start=None, end=None) -> pd.Series:
        self._check_id(series_id)
        query = "SELECT timestamp, value FROM series_values WHERE series_id=?"
        parameters: list[Any] = [series_id]
        if start is not None:
            query += " AND timestamp>=?"
            parameters.append(_timestamp(start))
        if end is not None:
            query += " AND timestamp<=?"
            parameters.append(_timestamp(end))
        query += " ORDER BY timestamp"
        rows = self.connection.execute(query, parameters).fetchall()
        if not rows:
            return pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"), name=series_id)
        index = pd.DatetimeIndex(pd.to_datetime([row["timestamp"] for row in rows], utc=True))
        data = [np.nan if row["value"] is None else float(row["value"]) for row in rows]
        return pd.Series(data, index=index, dtype=float, name=series_id)

    def update_value(self, series_id: str, timestamp, value: float | None) -> bool:
        self._check_id(series_id)
        if value is not None and not np.isfinite(float(value)):
            raise ValueError("Only finite numbers or None are allowed")
        with self.atomic():
            cursor = self.connection.execute(
                "UPDATE series_values SET value=? WHERE series_id=? AND timestamp=?",
                (value, series_id, _timestamp(timestamp)),
            )
        return cursor.rowcount > 0

    def list_series(self) -> list[dict[str, Any]]:
        rows = self.connection.execute("""
            SELECT series_id, COUNT(*) AS observations,
                   SUM(CASE WHEN value IS NULL THEN 1 ELSE 0 END) AS gaps
            FROM series_values GROUP BY series_id ORDER BY series_id
        """).fetchall()
        return [dict(row) for row in rows]

    def record_operation(self, series_id: str, kind: str, details: dict[str, Any]) -> str:
        self._check_id(series_id)
        if not kind:
            raise ValueError("Operation kind is required")
        operation_id = str(uuid4())
        with self.atomic():
            self.connection.execute(
                "INSERT INTO operations VALUES (?,?,?,?,?)",
                (operation_id, series_id, kind,
                 datetime.now(UTC).isoformat(),
                 json.dumps(details, default=str, allow_nan=False)),
            )
        return operation_id

    def get_operations(self, series_id: str) -> list[dict[str, Any]]:
        self._check_id(series_id)
        rows = self.connection.execute(
            "SELECT * FROM operations WHERE series_id=? ORDER BY created_at DESC",
            (series_id,),
        ).fetchall()
        return [{
            "operation_id": row["operation_id"], "series_id": row["series_id"],
            "kind": row["kind"], "created_at": row["created_at"],
            "details": json.loads(row["details_json"]),
        } for row in rows]

    def upsert_fundamentals(self, ticker: str, data: dict[str, Any],
                            *, as_of: str | None = None) -> None:
        self._check_id(ticker)
        if not isinstance(data, dict):
            raise TypeError("Fundamentals must be a mapping")
        stamp = _timestamp(as_of or datetime.now(UTC))
        payload = json.dumps(data, default=str, allow_nan=False)
        with self.atomic():
            self.connection.execute("""
                INSERT INTO market_fundamentals(ticker,as_of,data_json) VALUES(?,?,?)
                ON CONFLICT(ticker) DO UPDATE
                SET as_of=excluded.as_of, data_json=excluded.data_json
            """, (ticker.upper(), stamp, payload))

    def select_fundamentals(self, ticker: str) -> dict[str, Any] | None:
        self._check_id(ticker)
        row = self.connection.execute(
            "SELECT as_of,data_json FROM market_fundamentals WHERE ticker=?",
            (ticker.upper(),),
        ).fetchone()
        return {**json.loads(row["data_json"]), "as_of": row["as_of"]} if row else None


    @staticmethod
    def _json(value: dict[str, Any]) -> str:
        return json.dumps(value, default=str, sort_keys=True, allow_nan=False)

    def create_construction_run(self, run_id: str, asset: str,
                                state: dict[str, Any]) -> None:
        self._check_id(run_id)
        self._check_id(asset)
        stage = state.get("stage")
        if stage != "awaiting_source_selection":
            raise ValueError("New construction runs must await source selection")
        now = datetime.now(UTC).isoformat()
        with self.atomic():
            self.connection.execute(
                "INSERT INTO construction_runs VALUES (?,?,?,?,?,?)",
                (run_id, asset, stage, self._json(state), now, now),
            )
            analyst = current_analyst()
            self.connection.execute("INSERT OR IGNORE INTO construction_analysts VALUES (?)", (analyst,))
            self.connection.execute("""
                INSERT INTO construction_run_context VALUES (?,?,(
                    SELECT run_id FROM construction_runs WHERE asset=? AND run_id<>?
                    AND json_extract(state_json,'$.asset_class') IS ?
                    ORDER BY created_at DESC,rowid DESC LIMIT 1))
            """, (run_id, analyst, asset, run_id, state.get("asset_class")))

    def get_construction_run(self, run_id: str) -> dict[str, Any]:
        self._check_id(run_id)
        row = self.connection.execute(
            "SELECT r.*,h.analyst,h.previous_run_id,h.is_current FROM construction_runs r "
            "JOIN construction_history h USING(run_id) WHERE r.run_id=?", (run_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Unknown construction run: {run_id}")
        candidates = self.connection.execute(
            "SELECT * FROM construction_candidates WHERE run_id=? ORDER BY source",
            (run_id,),
        ).fetchall()
        events = self.connection.execute(
            "SELECT * FROM construction_events WHERE run_id=? ORDER BY created_at, rowid",
            (run_id,),
        ).fetchall()
        return {
            "run_id": row["run_id"], "asset": row["asset"],
            "analyst": row["analyst"], "previous_run_id": row["previous_run_id"],
            "is_current": bool(row["is_current"]), "stage": row["stage"], "created_at": row["created_at"],
            "updated_at": row["updated_at"], "state": json.loads(row["state_json"]),
            "candidates": [
                {"source": r["source"], "series_id": r["series_id"],
                 "score_series_id": r["score_series_id"],
                 "quality": json.loads(r["quality_json"])} for r in candidates
            ],
            "events": [
                {"event_id": r["event_id"], "from": r["stage_from"],
                 "to": r["stage_to"], "event": r["event"], "actor": r["actor"],
                 "created_at": r["created_at"],
                 "details": json.loads(r["details_json"])} for r in events
            ],
        }

    def list_construction_runs(self) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT h.*, COALESCE(json_extract(r.state_json,'$.description'),'') AS description "
            "FROM construction_history h JOIN construction_runs r USING(run_id) "
            "ORDER BY h.updated_at DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    def save_stage_trace(self, run_id, stage, session_id, trace):
        with self.atomic():
            self.connection.execute("INSERT INTO construction_traces SELECT ?,?,?,?,?,? "
                                    "WHERE EXISTS (SELECT 1 FROM construction_runs WHERE run_id=?)",
                (trace.trace_id, run_id, session_id, stage, json.dumps(trace.events), datetime.now(UTC).isoformat(), run_id))

    def stage_traces(self, run_id):
        return [dict(trace_id=row["trace_id"], session_id=row["session_id"], stage=row["stage"],
                     events=json.loads(row["events_json"])) for row in self.connection.execute(
            "SELECT * FROM construction_traces WHERE run_id=? ORDER BY created_at DESC", (run_id,))]

    def delete_construction_run(self, run_id: str) -> None:
        """Delete one run and its owned series atomically. Relink surviving revisions."""
        with self.atomic():
            run = self.get_construction_run(run_id)
            self.connection.execute("UPDATE construction_run_context SET previous_run_id=? "
                                    "WHERE previous_run_id=?", (run["previous_run_id"], run_id))
            for table in ("construction_candidates", "construction_events", "construction_lineage"):
                self.connection.execute(f"DELETE FROM {table} WHERE run_id=?", (run_id,))
            prefix = f"construction/{run_id}/"
            for table in ("operations", "series_values"):
                self.connection.execute(f"DELETE FROM {table} WHERE substr(series_id,1,?)=?",
                                        (len(prefix), prefix))
            self.connection.execute("DELETE FROM construction_runs WHERE run_id=?", (run_id,))

    def transition_construction_run(self, run_id: str, expected_stage: str,
                                    new_stage: str, state: dict[str, Any],
                                    *, actor: str, event: str,
                                    details: dict[str, Any]) -> None:
        self._check_id(run_id)
        self._check_id(actor)
        if state.get("stage") != new_stage:
            raise ValueError("New state must include the new stage")
        stamp = datetime.now(UTC).isoformat()
        with self.atomic():
            change = self.connection.execute(
                "UPDATE construction_runs SET stage=?,state_json=?,updated_at=? "
                "WHERE run_id=? AND stage=?",
                (new_stage, self._json(state), stamp, run_id, expected_stage),
            )
            if change.rowcount != 1:
                raise ValueError("Construction stage changed or run does not exist; refresh")
            self.connection.execute(
                "INSERT INTO construction_events VALUES (?,?,?,?,?,?,?,?)",
                (str(uuid4()), run_id, expected_stage, new_stage, event, actor,
                 stamp, self._json(details)),
            )

    def add_construction_candidate(self, run_id: str, source: str,
                                   series_id: str, quality: dict[str, Any],
                                   *, score_series_id: str | None = None) -> None:
        self._check_id(source)
        self._check_id(series_id)
        with self.atomic():
            self.connection.execute(
                "INSERT INTO construction_candidates VALUES (?,?,?,?,?)",
                (run_id, source, series_id, score_series_id, self._json(quality)),
            )

    def put_construction_lineage(self, run_id: str,
                                 entries: list[tuple[str, str]]) -> None:
        with self.atomic():
            self.connection.execute("DELETE FROM construction_lineage WHERE run_id=?", (run_id,))
            self.connection.executemany(
                "INSERT INTO construction_lineage(run_id,timestamp,source) VALUES(?,?,?)",
                [(run_id, str(t), s) for t, s in entries],
            )

    def get_construction_lineage(self, run_id: str) -> list[dict[str, str]]:
        rows = self.connection.execute(
            "SELECT timestamp,source FROM construction_lineage WHERE run_id=? ORDER BY timestamp",
            (run_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def record_construction_reasoning(self, run_id: str, stage: str, *,
                                      mode: str, agent: str, model: str,
                                      recommendation: str, explanation: str,
                                      evidence: dict[str, Any]) -> None:
        """Save externally observable rationale, never hidden chain-of-thought."""
        if mode not in {"deterministic", "llm", "rl"}:
            raise ValueError("Unknown mode")
        with self.atomic():
            self.connection.execute(
                "INSERT INTO construction_reasoning VALUES (?,?,?,?,?,?,?,?,?,?)",
                (uuid4().hex, run_id, stage, mode, agent, model,
                 recommendation[:200], explanation[:4000], self._json(evidence),
                 datetime.now(UTC).isoformat()),
            )

    def get_construction_reasoning(self, run_id: str) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT * FROM construction_reasoning WHERE run_id=? ORDER BY created_at, rowid",
            (run_id,),
        ).fetchall()
        return [{"id": r["id"], "stage": r["stage"], "mode": r["mode"],
                 "agent": r["agent"], "model": r["model"],
                 "recommendation": r["recommendation"], "explanation": r["explanation"],
                 "evidence": json.loads(r["evidence_json"]),
                 "created_at": r["created_at"]} for r in rows]

    @staticmethod
    def _check_id(series_id: str) -> None:
        if not isinstance(series_id, str) or not series_id.strip():
            raise ValueError("A non-empty series ID is required")

    # LLM agent workflow persistence (compact state, references not raw data).
    def create_agent_run(self, run_id: str, workflow: str, request: dict[str, Any]) -> None:
        self._check_id(run_id)
        self._check_id(workflow)
        if any(key in request for key in ("api_token", "token", "password", "raw_series")):
            raise ValueError("Agent run must not persist credentials or raw series")
        now = datetime.now(UTC).isoformat()
        with self.atomic():
            self.connection.execute(
                "INSERT INTO agent_runs VALUES(?,?,'running',?,'',?,?)",
                (run_id, workflow, self._json(request), now, now))

    def update_agent_run(self, run_id: str, status: str, summary: str) -> None:
        if status not in {"running", "completed", "failed", "awaiting_approval", "rejected", "needs_review"}:
            raise ValueError("Invalid agent run status")
        with self.atomic():
            cursor = self.connection.execute(
                "UPDATE agent_runs SET status=?, summary=?, updated_at=? WHERE run_id=?",
                (status, summary[:3000], datetime.now(UTC).isoformat(), run_id))
            if not cursor.rowcount:
                raise KeyError(run_id)

    def get_agent_run(self, run_id: str) -> dict[str, Any]:
        row = self.connection.execute(
            "SELECT * FROM agent_runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(run_id)
        return {**dict(row), "request": json.loads(row["request_json"])}

    def add_agent_event(self, run_id: str, agent_id: str, event: str,
                        summary: str, details: dict[str, Any] | None = None) -> str:
        event_id = uuid4().hex
        with self.atomic():
            self.connection.execute(
                "INSERT INTO agent_events VALUES(?,?,?,?,?,?,?)",
                (event_id, run_id, agent_id, event, summary[:800],
                 self._json(details or {}), datetime.now(UTC).isoformat()))
        return event_id

    def list_agent_events(self, run_id: str) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT * FROM agent_events WHERE run_id=? ORDER BY rowid", (run_id,)).fetchall()
        return [{**dict(row), "details": json.loads(row["details_json"])} for row in rows]

    def add_agent_artifact(self, artifact_id: str, run_id: str, agent_id: str,
                           kind: str, path: str, metadata: dict[str, Any]) -> None:
        with self.atomic():
            self.connection.execute(
                "INSERT INTO agent_artifacts VALUES(?,?,?,?,?,?,?)",
                (artifact_id, run_id, agent_id, kind, path, self._json(metadata),
                 datetime.now(UTC).isoformat()))

    def list_agent_artifacts(self, run_id: str) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT * FROM agent_artifacts WHERE run_id=? ORDER BY rowid",
            (run_id,)).fetchall()
        return [{**dict(row), "metadata": json.loads(row["metadata_json"])} for row in rows]

    def request_agent_approval(self, run_id: str, agent_id: str,
                               reason: str, details: dict[str, Any]) -> dict[str, Any]:
        self.get_agent_run(run_id)  # FK + friendly unknown-run error
        gate_id = f'{run_id}:{agent_id}'
        now = datetime.now(UTC).isoformat()
        with self.atomic():
            self.connection.execute('''
                INSERT OR IGNORE INTO agent_approvals
                (gate_id, run_id, agent_id, reason, status, details_json, created_at)
                VALUES(?,?,?,?,'pending',?,?)
            ''', (gate_id, run_id, agent_id, reason[:350],
                  self._json(details), now))
        row = self.connection.execute('SELECT * FROM agent_approvals WHERE gate_id=?',
                                      (gate_id,)).fetchone()
        return {**dict(row), 'details': json.loads(row['details_json'])}

    def get_pending_agent_approval(self, run_id: str) -> dict[str, Any] | None:
        row = self.connection.execute('''SELECT * FROM agent_approvals
            WHERE run_id=? AND status='pending' ORDER BY created_at LIMIT 1''', (run_id,)).fetchone()
        return ({**dict(row), 'details': json.loads(row['details_json'])} if row else None)

    def get_agent_approval(self, run_id: str, agent_id: str) -> dict[str, Any] | None:
        row = self.connection.execute('''SELECT * FROM agent_approvals
            WHERE run_id=? AND agent_id=?''', (run_id,agent_id)).fetchone()
        return ({**dict(row), 'details':json.loads(row['details_json'])} if row else None)

    def decide_agent_approval(self, run_id: str, gate_id: str, *,
                              actor: str, decision: str, reason: str) -> dict[str, Any]:
        if decision not in {'approved', 'rejected'}:
            raise ValueError('Approval decision must be approved or rejected')
        if not actor.strip() or actor.strip().lower() in {'llm', 'agent', 'system', 'anonymous'}:
            raise ValueError('Approval requires a named human actor')
        if not gate_id.startswith(run_id + ':'):
            raise ValueError('Approval gate does not belong to this run')
        now = datetime.now(UTC).isoformat()
        with self.atomic():
            cur = self.connection.execute('''UPDATE agent_approvals
                SET status=?, actor=?, decision_reason=?, decided_at=?
                WHERE gate_id=? AND run_id=? AND status='pending' ''',
                (decision, actor.strip()[:120], reason[:1000], now, gate_id, run_id))
            if cur.rowcount != 1:
                raise ValueError('Approval is missing or already decided')
        row = self.connection.execute('SELECT * FROM agent_approvals WHERE gate_id=?',
                                      (gate_id,)).fetchone()
        return {**dict(row), 'details': json.loads(row['details_json'])}

    def record_agent_verification(self, run_id: str, *, status: str,
                                  findings: dict[str, Any]) -> str:
        if status not in {'passed', 'warning', 'failed', 'rejected'}:
            raise ValueError('Invalid verification status')
        verification_id = uuid4().hex
        with self.atomic():
            self.connection.execute('''INSERT INTO agent_verifications
                (verification_id,run_id,status,findings_json,created_at)
                VALUES(?,?,?,?,?)''', (verification_id, run_id, status,
                self._json(findings), datetime.now(UTC).isoformat()))
        return verification_id

    def list_agent_verifications(self, run_id: str) -> list[dict[str, Any]]:
        rows = self.connection.execute('SELECT * FROM agent_verifications WHERE run_id=? ORDER BY rowid',
                                       (run_id,)).fetchall()
        return [{**dict(row), 'findings': json.loads(row['findings_json'])} for row in rows]

    def add_agent_feedback(self, run_id: str, actor: str, decision: str,
                           comment: str, metadata: dict[str, Any] | None = None) -> str:
        if decision not in {'accepted', 'needs_revision', 'rejected'}:
            raise ValueError('Invalid feedback decision')
        if not actor.strip() or actor.strip().lower() in {'llm', 'agent', 'system', 'anonymous'}:
            raise ValueError('Human feedback needs a named actor')
        feedback_id = uuid4().hex
        with self.atomic():
            self.connection.execute('''INSERT INTO agent_feedback
                (feedback_id,run_id,actor,decision,comment,metadata_json,created_at)
                VALUES(?,?,?,?,?,?,?)''', (feedback_id, run_id, actor.strip()[:120],
                  decision, comment[:1600], self._json(metadata or {}),
                  datetime.now(UTC).isoformat()))
        return feedback_id

    def list_agent_feedback(self, run_id: str) -> list[dict[str, Any]]:
        rows = self.connection.execute('SELECT * FROM agent_feedback WHERE run_id=? ORDER BY rowid',
                                       (run_id,)).fetchall()
        return [{**dict(row), 'metadata': json.loads(row['metadata_json'])} for row in rows]

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args) -> None:
        self.close()
