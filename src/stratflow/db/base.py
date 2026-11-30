"""Portable database operations, deliberately avoiding backend-specific SQL in callers."""

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd


class DBStore(ABC):
    @abstractmethod
    def insert_series(self, series_id: str, data: pd.Series, *, replace: bool = False) -> int:
        """Insert a series; replacement is atomic and explicit."""

    @abstractmethod
    def upsert_series(self, series_id: str, data: pd.Series) -> int:
        """Insert new ticks and update matching ticks."""

    @abstractmethod
    def select_series(self, series_id: str, start=None, end=None) -> pd.Series:
        """Load a chronologically ordered series, including missing values."""

    @abstractmethod
    def update_value(self, series_id: str, timestamp, value: float | None) -> bool:
        """Update an existing timestamp. Never insert implicitly."""

    @abstractmethod
    def list_series(self) -> list[dict[str, Any]]:
        """List stored series and observation counts."""

    @abstractmethod
    def record_operation(self, series_id: str, kind: str, details: dict[str, Any]) -> str:
        """Persist a gap filling/anomaly/contraction audit summary."""

    @abstractmethod
    def get_operations(self, series_id: str) -> list[dict[str, Any]]:
        """Return operations in descending time order."""

    @abstractmethod
    def upsert_fundamentals(self, ticker: str, data: dict[str, Any],
                            *, as_of: str | None = None) -> None:
        """Persist a source-labelled fundamental snapshot for a ticker."""

    @abstractmethod
    def select_fundamentals(self, ticker: str) -> dict[str, Any] | None:
        """Load a previously saved snapshot; never trigger an external query."""


    # --- Durable, resumable two-approval construction workflows ---
    @abstractmethod
    def create_construction_run(self, run_id: str, asset: str,
                                state: dict[str, Any]) -> None:
        """Create a new run with explicit stage and immutable identity."""

    @abstractmethod
    def get_construction_run(self, run_id: str) -> dict[str, Any]:
        """Retrieve run state, source metadata and review decisions."""

    @abstractmethod
    def list_construction_runs(self) -> list[dict[str, Any]]:
        """List persisted run summaries without loading price observations."""

    @abstractmethod
    def transition_construction_run(self, run_id: str, expected_stage: str,
                                    new_stage: str, state: dict[str, Any],
                                    *, actor: str, event: str,
                                    details: dict[str, Any]) -> None:
        """Atomic stage change and append-only approval/audit event."""

    @abstractmethod
    def add_construction_candidate(self, run_id: str, source: str,
                                   series_id: str, quality: dict[str, Any],
                                   *, score_series_id: str | None = None) -> None:
        """Persist candidate metadata, data reference and quality results."""

    @abstractmethod
    def put_construction_lineage(self, run_id: str,
                                 entries: list[tuple[str, str]]) -> None:
        """Record which vendor supplied each selected timestamp."""

    @abstractmethod
    def get_construction_lineage(self, run_id: str) -> list[dict[str, str]]:
        """Return timestamp-to-vendor lineage for the approved candidate merge."""

    @abstractmethod
    def record_construction_reasoning(self, run_id: str, stage: str, *,
                                      mode: str, agent: str, model: str,
                                      recommendation: str, explanation: str,
                                      evidence: dict[str, Any]) -> None:
        """Persist observable recommendation, not hidden model chain-of-thought."""

    @abstractmethod
    def get_construction_reasoning(self, run_id: str) -> list[dict[str, Any]]:
        """Query visible decisions by run for dashboard and trace export."""

    @abstractmethod
    def delete_construction_run(self, run_id: str) -> None:
        """Delete run-owned records and preserve the surviving revision chain."""

    @abstractmethod
    def save_stage_trace(self, run_id, stage, session_id, trace):
        """Persist observable stage events, including failed operations."""

    @abstractmethod
    def stage_traces(self, run_id):
        """Return recorded stage executions in reverse chronological order."""

    # --- LLM agent graph run records / artifact references ---
    @abstractmethod
    def create_agent_run(self, run_id: str, workflow: str, request: dict[str, Any]) -> None:
        """Create a graph run; never store raw price vectors or credentials."""

    @abstractmethod
    def update_agent_run(self, run_id: str, status: str, summary: str) -> None:
        """Update run status and bounded final summary."""

    @abstractmethod
    def get_agent_run(self, run_id: str) -> dict[str, Any]:
        """Load run and compact metadata."""

    @abstractmethod
    def add_agent_event(self, run_id: str, agent_id: str, event: str,
                        summary: str, details: dict[str, Any] | None = None) -> str:
        """Append a compact, auditable tool or decision event."""

    @abstractmethod
    def list_agent_events(self, run_id: str) -> list[dict[str, Any]]:
        """Read agent decisions in chronological order."""

    @abstractmethod
    def add_agent_artifact(self, artifact_id: str, run_id: str, agent_id: str,
                           kind: str, path: str, metadata: dict[str, Any]) -> None:
        """Register a file reference; large files are stored outside the graph state."""

    @abstractmethod
    def list_agent_artifacts(self, run_id: str) -> list[dict[str, Any]]:
        """List artifact handles for a workflow run."""

    # --- Paused workflow approvals and independently verified outcomes ---
    @abstractmethod
    def request_agent_approval(self, run_id: str, agent_id: str,
                               reason: str, details: dict[str, Any]) -> dict[str, Any]:
        """Idempotently register an open approval gate for a resumable graph."""

    @abstractmethod
    def get_pending_agent_approval(self, run_id: str) -> dict[str, Any] | None:
        """Find the pending approval; there may be only one open gate per run."""

    @abstractmethod
    def get_agent_approval(self, run_id: str, agent_id: str) -> dict[str, Any] | None:
        """Check a named approval gate using DBStore, not direct SQL."""

    @abstractmethod
    def decide_agent_approval(self, run_id: str, gate_id: str, *,
                              actor: str, decision: str, reason: str) -> dict[str, Any]:
        """Atomically decide an open gate. Never allow an LLM to be the actor."""

    @abstractmethod
    def record_agent_verification(self, run_id: str, *, status: str,
                                  findings: dict[str, Any]) -> str:
        """Persist independent checks of an agent workflow result."""

    @abstractmethod
    def list_agent_verifications(self, run_id: str) -> list[dict[str, Any]]:
        """Read saved verification outcomes in chronological order."""

    @abstractmethod
    def add_agent_feedback(self, run_id: str, actor: str, decision: str,
                           comment: str, metadata: dict[str, Any] | None = None) -> str:
        """Store human review of verification/outcome for later policy improvement."""

    @abstractmethod
    def list_agent_feedback(self, run_id: str) -> list[dict[str, Any]]:
        """List recorded human feedback without exposing raw market data."""

    @abstractmethod
    def close(self) -> None:
        """Close the underlying connection."""
