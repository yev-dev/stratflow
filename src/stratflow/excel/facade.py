"""Stable Excel-facing API over production and research services.

No xlwings dependency here: usable by notebook, CLI, tests and Excel. Excel
functions consume typed/pandas values and call the same service factories as
the dashboard. Construction changes are durable and require named reviewers.
"""
from __future__ import annotations
from dataclasses import replace
from typing import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from stratflow.config import AppConfig, GAP_METHODS
from stratflow.services.research import ResearchService, ModelEvaluationService
from stratflow.services.construction_orchestrator import ConstructionOrchestrator
from stratflow.gap_filling.factory import create_gap_filler
from stratflow.market_data import create_market_data_provider
from stratflow.market_data.base import MarketDataQuery, parse_tickers
from stratflow.llm_agents import AgentWorkflowService, AgentRequest


CAPABILITIES: dict[str, str] = {
    "anomaly": "Score a date/value series using configured statistical, ML, vector or RAG detection",
    "gap_fill": "Reconstruct missing values using shared fill and optional proxy strategies",
    "research": "Benchmark available gap-filling methods on common simulated holdouts",
    "resample": "Resample price/rate/return series using explicit financial aggregation rules",
    "evaluation": "Backtest reconstruction and measure distribution drift",
    "market_data": "Read local or supported remote market-data provider",
    "construction": "Start, inspect, advise, source-approve, propose and final-approve a persisted workflow",
    "agents": "Run a configured specialist or workflow with bounded parameters",
    "stored_series": "Read existing approved or stored series by identifier",
    "document_intelligence": "Manage indexed documents, search evidence, ask grounded RAG questions, and export reports",
}


def validate_series(series: pd.Series, *, allow_all_missing: bool = False) -> pd.Series:
    """Reject mixed types, duplicates, infinities and oversized Excel inputs."""
    if not isinstance(series, pd.Series) or not isinstance(series.index, pd.DatetimeIndex):
        raise TypeError("Expected a date-indexed pandas Series from Excel")
    if len(series) > 100_000 or len(series) < 3 or series.index.has_duplicates:
        raise ValueError("Provide 3..100000 rows with unique dates")
    clean = pd.to_numeric(series, errors="raise").astype(float).sort_index()
    if np.isinf(clean.to_numpy()).any():
        raise ValueError("Infinite values are not permitted")
    if clean.dropna().empty and not allow_all_missing:
        raise ValueError("Series contains no observed prices")
    return clean


class StratFlowExcelService:
    """Dependency-light adapter providing a common production/research interface."""

    def __init__(self, config: AppConfig):
        self.config = config

    @staticmethod
    def capabilities() -> pd.DataFrame:
        return pd.DataFrame([{"feature": k, "description": v} for k, v in CAPABILITIES.items()])

    def anomaly(self, series: pd.Series, method: str = "statistical", *,
                proxy: pd.Series | None = None) -> tuple[pd.DataFrame, dict]:
        """Call canonical detection factory; return scores and compact summary."""
        clean = validate_series(series)
        aligned = pd.DataFrame({"proxy": validate_series(proxy).reindex(clean.index)}) if proxy is not None else None
        result = ResearchService(self.config).detect(clean, method,
                                                       proxies=aligned if method == "proxy_rag" else None)
        return result.data, result.summary

    def gap_fill(self, series: pd.Series, *, method: str = "forward_fill",
                 proxy: pd.Series | None = None,
                 allow_lookahead: bool = False) -> pd.DataFrame:
        """Fill missing ticks; observed values are unchanged by the common factory."""
        clean = validate_series(series)
        if method not in GAP_METHODS:
            raise ValueError(f"Unknown gap method {method}")
        params = replace(self.config.gap_filling, method=method,
                         allow_lookahead=allow_lookahead)
        filler = create_gap_filler(params, proxy=validate_series(proxy).reindex(clean.index)
                                   if proxy is not None else None)
        result = filler.fill(clean)
        return pd.DataFrame({"original": clean, "reconstructed": result.filled,
                             "imputed": result.missing_mask & result.filled.notna()})

    def research(self, series: pd.Series, *, methods: tuple[str, ...] = ("forward_fill", "kalman"),
                 missing_fraction: float = 0.1, seed: int = 42) -> pd.DataFrame:
        """Compare repair algorithms using a common holdout mask; never publishes."""
        comparison = ResearchService(self.config).compare_gap_methods(
            validate_series(series), methods, missing_fraction=missing_fraction, seed=seed)
        return comparison.metrics

    def resample(self, series: pd.Series, *, frequency: str = "W-FRI",
                 rule: str = "last") -> pd.Series:
        """Apply canonical finance-aware aggregation (no implicit price averaging)."""
        return ResearchService.resample(validate_series(series), frequency=frequency, rule=rule)

    def backtest(self, series: pd.Series, *, methods: tuple[str, ...] = ("forward_fill", "kalman"),
                 fraction: float = 0.1) -> pd.DataFrame:
        """Return reconstruction RMSE/MAE over equal withheld observations."""
        return ModelEvaluationService(self.config).backtest_gap_methods(
            validate_series(series), methods, missing_fraction=fraction).metrics

    def evaluate_detectors(self, series: pd.Series, known_dates: list[pd.Timestamp], *,
                           methods: tuple[str, ...] = ("statistical", "ml", "vector")) -> pd.DataFrame:
        """Compare flagged dates against reviewed truth; no synthetic labels invented."""
        result = ModelEvaluationService(self.config).evaluate_detectors(
            validate_series(series), methods, known_anomalies=known_dates)
        return result.metrics

    def drift(self, reference: pd.Series, current: pd.Series) -> dict:
        """Calculate canonical distribution drift metrics for two historical periods."""
        return ModelEvaluationService(self.config).evaluate_drift(
            validate_series(reference), validate_series(current)).metrics

    def market_data(self, ticker: str, *, provider: str = "local", action: str = "historical",
                    start: str | None = None, end: str | None = None) -> pd.DataFrame:
        """Read provider through the established factory, never scrape from VBA."""
        query = MarketDataQuery(action=action,
                                tickers=parse_tickers(ticker, limit=self.config.market_data.max_tickers),
                                provider=provider, start=start, end=end)
        with create_market_data_provider(self.config.market_data, self.config.database,
                                         provider=provider) as backend:
            if query.action == "latest":
                result = backend.latest(query.tickers)
            elif query.action == "fundamentals":
                result = backend.fundamentals(query.tickers)
            else:
                result = backend.historical(query.tickers, start=start, end=end,
                                            interval=query.interval)
        return result.frame

    def list_series(self) -> pd.DataFrame:
        """Read series metadata from SQLite, without modifying construction state."""
        from stratflow.db.factory import create_db_store
        with create_db_store(self.config.database) as store:
            return pd.DataFrame(store.list_series())

    def get_series(self, series_id: str) -> pd.Series:
        """Read stored series by explicit identifier; no arbitrary SQL."""
        from stratflow.db.factory import create_db_store
        with create_db_store(self.config.database) as store:
            return store.select_series(series_id)

    # Document Intelligence uses the same portable service API as Streamlit and Jupyter.
    # All heavy host integrations are loaded lazily; importing Excel never starts a model.
    def document_service(self):
        """Return the host-composed, portable DocumentIntelligenceService."""
        from stratflow.integrations.document_intelligence import create_document_intelligence
        return create_document_intelligence(self.config)

    def document_types(self) -> pd.DataFrame:
        """List registered document classifications using the shared index."""
        return pd.DataFrame({"document_type": self.document_service().document_types()})

    def documents(self, *, scope: str = "main") -> pd.DataFrame:
        """Read indexed document metadata, including reference collection entries."""
        return pd.DataFrame(self.document_service().list_documents(scope=scope))

    def ingest_document(self, path: str | Path, *, document_type: str = "Reference Document",
                        scope: str = "main", embedding_model: str | None = None) -> dict:
        """Ingest exactly one explicitly selected local file, never a directory/glob."""
        from document_intelligence import DocumentInput
        selected = Path(path).expanduser()
        if not selected.is_file() or selected.is_symlink():
            raise ValueError("Select a real local document file (not a folder or symlink)")
        if selected.stat().st_size > self.config.rag.max_upload_mb * 1024 * 1024:
            raise ValueError("Document exceeds the configured maximum upload size")
        model = embedding_model or self.config.embedding.model
        records = self.document_service().ingest(
            [DocumentInput(selected.name, selected.read_bytes(), document_type, scope)],
            embedding_model=model)
        return records[0]

    def search_documents(self, query: str, *, scope: str = "main",
                         embedding_model: str | None = None,
                         document_ids: Sequence[str] = (),
                         limit: int | None = None, full_scan: bool = False) -> pd.DataFrame:
        """Return citations and bounded evidence snippets without invoking an LLM."""
        hits = self.document_service().search(
            query, embedding_model=embedding_model or self.config.embedding.model,
            scope=scope, limit=limit or self.config.rag.top_k,
            document_ids=tuple(document_ids), full_scan=full_scan)
        return pd.DataFrame([{"document_id": h.document_id, "document": h.document,
                              "page": h.page, "chunk": h.chunk,
                              "similarity": h.similarity, "citation": h.citation,
                              "passage": h.text[:1600]} for h in hits],
                            columns=["document_id", "document", "page", "chunk",
                                     "similarity", "citation", "passage"])

    def ask_documents(self, prompt: str, *, document_ids: Sequence[str] = (),
                      reference_document_id: str | None = None,
                      use_react: bool = False):
        """Ask an evidence-grounded question using the configured LiteLLM client.

        Excel transmits only a short instruction and document IDs. The existing
        RAG processor controls evidence selection, shortlisting and token limits.
        """
        from document_intelligence import Question
        if not self.config.llm.enabled:
            raise ValueError("Enable the selected LLM in Control!B19 to ask questions")
        if len(prompt) > 4000:
            raise ValueError("Document question is limited to 4000 characters")
        return self.document_service().ask(Question(
            prompt=prompt, document_ids=tuple(document_ids),
            reference_document_id=reference_document_id or None,
            use_react=use_react, max_agent_steps=self.config.construction.max_agent_steps))

    def export_document_answer(self, result, prompt: str, *, format: str = "docx") -> bytes:
        """Render an answer as Word/PDF using the shared report exporter."""
        return self.document_service().report(result, prompt, format=format)

    def reindex_documents(self, document_ids: Sequence[str], *,
                          embedding_model: str | None = None) -> pd.DataFrame:
        """Rebuild embeddings for explicit IDs without changing their source files."""
        return pd.DataFrame(self.document_service().reindex(
            tuple(document_ids), embedding_model=embedding_model or self.config.embedding.model))

    def delete_documents(self, document_ids: Sequence[str]) -> int:
        """Delete explicitly identified documents after caller-side user confirmation."""
        return self.document_service().delete_documents(tuple(document_ids))

    def update_document_summary(self, document_id: str, summary: str) -> bool:
        """Update a stored extractive/editorial summary with an explicit document ID."""
        return self.document_service().update_summary(document_id, summary)

    def start_construction(self, asset: str, sources: Mapping[str, pd.Series], *,
                           asset_class: str = "EQUITY", mode: str = "deterministic",
                           detector: str = "statistical") -> str:
        """Screen vendors through the same LangGraph-backed construction service."""
        clean = {name: validate_series(series) for name, series in sources.items()}
        with ConstructionOrchestrator(self.config) as flow:
            return flow.start(asset, clean, asset_class=asset_class, mode=mode,
                              anomaly_method=detector)

    def construction_runs(self) -> pd.DataFrame:
        with ConstructionOrchestrator(self.config) as flow:
            return pd.DataFrame(flow.service.list_runs())

    def construction_state(self, run_id: str) -> dict:
        with ConstructionOrchestrator(self.config) as flow:
            return flow.service.get(run_id)

    def construction_compare(self, run_id: str) -> pd.DataFrame:
        """Retrieve stored before/after observations for human Gate 2 review."""
        with ConstructionOrchestrator(self.config) as flow:
            return flow.service.compare(run_id)

    def construction_advice(self, run_id: str, *, stage: str) -> dict:
        """Read-only stage recommendation; does not advance approval state."""
        with ConstructionOrchestrator(self.config) as flow:
            return vars(flow.advise(run_id, stage))

    def approve_sources(self, run_id: str, source_priority: list[str], *,
                        actor: str, comment: str = "Approved in Excel") -> None:
        """Human approval 1; explicit actor and selected vendor order required."""
        if not actor.strip() or not source_priority:
            raise ValueError("Source approval requires a named reviewer and source priority")
        with ConstructionOrchestrator(self.config) as flow:
            flow.approve_sources(run_id, source_priority, actor=actor, comment=comment)

    def propose_candidate(self, run_id: str, *, method: str,
                          allow_lookahead: bool = False) -> dict:
        """Construct an unapproved candidate; proxy must already be attached to run."""
        with ConstructionOrchestrator(self.config) as flow:
            return flow.build_candidate(run_id, method=method,
                                        allow_lookahead=allow_lookahead)

    def attach_proxy(self, run_id: str, proxy: pd.Series, *, actor: str) -> str:
        with ConstructionOrchestrator(self.config) as flow:
            return flow.attach_proxy(run_id, validate_series(proxy),
                                      name="Excel supplied proxy", actor=actor)

    def finalize(self, run_id: str, *, approve: bool, actor: str,
                 comment: str = "Reviewed in Excel") -> str | None:
        """Human approval 2; no Excel function publishes without a named decision."""
        if not actor.strip():
            raise ValueError("Final decision requires a named reviewer")
        with ConstructionOrchestrator(self.config) as flow:
            return flow.review_final(run_id, approve=approve, actor=actor, comment=comment)

    def agent(self, prompt: str, *, agent_id: str = "anomaly_detection",
              workflow_id: str = "", llm_enabled: bool = False,
              params: dict | None = None) -> dict:
        """Use existing allowlisted agent registry, persisting execution and report IDs.

        The prompt must contain instructions/IDs, never raw prices. Credentials
        are obtained from local env/profile settings, not spreadsheet cells.
        """
        from stratflow.llm_agents.workflows import AgentWorkflowService
        request = AgentRequest(prompt=prompt[:2500],
                               agent=None if workflow_id else agent_id,
                               workflow=workflow_id or None,
                               parameters=params or {}, llm_enabled=llm_enabled)
        with AgentWorkflowService(self.config) as service:
            result = service.run(request)
        return {"run_id": result.run_id, "status": result.status,
                "answer": result.answer[:4000],
                "artifacts": ",".join(result.artifact_ids)}
