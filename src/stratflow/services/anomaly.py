"""Stable factory/service contract for every anomaly detection implementation.

Do not use the LangGraph implementation or detector internals in consumers:
all callers use create_anomaly_service(kind).analyze(...) regardless of method.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
from typing import Any

import pandas as pd

from stratflow.anomaly_rag.instructions import AnomalyInstruction, load_instruction_library
from stratflow.anomaly_rag.proxies import ProxyAnomalyRAGProcessor
from stratflow.anomaly_rag.workflow import AnomalyRAGProcessor, AnomalyRAGReport
from stratflow.config import AppConfig, Settings
from stratflow.pipeline import AnomalyPipeline
from stratflow.clients import create_llm_client
from stratflow.explainers import LiteLLMExplainer

ANOMALY_METHODS = ("statistical", "vector", "ml", "rag", "proxy_rag")


@dataclass(frozen=True)
class DetectionResult:
    method: str
    data: pd.DataFrame
    threshold: float
    summary: dict[str, Any]
    explanation: str
    nearest_patterns: list[dict[str, Any]] | None = None
    embedding_projection: Any = None
    raw_rag_report: AnomalyRAGReport | None = None


class AnomalyDetectionService(ABC):
    """Uniform entry point for detection on constructed or uploaded series."""

    @abstractmethod
    def analyze(self, series: pd.Series, *, proxies: pd.DataFrame | None = None,
                known_labels: list[pd.Timestamp] | None = None) -> DetectionResult:
        """Return scores, flags, event metadata and an explanation."""


class _ConventionalService(AnomalyDetectionService):
    def __init__(self, settings: Settings, explainer=None):
        self.settings = settings
        self.explainer = explainer

    def analyze(self, series: pd.Series, *, proxies: pd.DataFrame | None = None,
                known_labels: list[pd.Timestamp] | None = None) -> DetectionResult:
        if proxies is not None:
            raise ValueError("Proxies are only supported by the proxy_rag method")
        report = AnomalyPipeline(self.settings, explainer=self.explainer).analyze(series)
        return DetectionResult(
            self.settings.detector, report.data, report.threshold, report.summary,
            report.explanation, report.nearest_patterns, report.embedding_projection,
        )


class _RAGService(AnomalyDetectionService):
    def __init__(self, kind: str, config: AppConfig, parameters: AnomalyInstruction,
                 template: str, *, llm_enabled: bool = False):
        self.kind = kind
        self.config = config
        self.parameters = parameters
        self.template = template
        self.llm_enabled = llm_enabled

    def analyze(self, series: pd.Series, *, proxies: pd.DataFrame | None = None,
                known_labels: list[pd.Timestamp] | None = None) -> DetectionResult:
        if self.kind == "proxy_rag":
            if proxies is None:
                raise ValueError("proxy_rag requires one or more aligned proxy price series")
            report = ProxyAnomalyRAGProcessor(
                self.config, llm_enabled=self.llm_enabled,
            ).run(series, proxies, self.parameters, template=self.template,
                  known_labels=known_labels)
        else:
            if proxies is not None:
                raise ValueError("Only proxy_rag accepts proxy inputs")
            report = AnomalyRAGProcessor(
                self.config, llm_enabled=self.llm_enabled,
            ).run(series, self.parameters, template=self.template,
                  known_labels=known_labels)
        frame = report.scores.rename(columns={"retrieval_score": "retrieval_distance"})
        frame = frame.assign(score=frame["z_score"])
        flags = frame["is_anomaly"]
        frame["event_id"] = (flags & ~flags.shift(fill_value=False)).cumsum().where(
            flags).astype("Int64")
        return DetectionResult(
            self.kind, frame, self.parameters.z_score_threshold,
            {**report.summary, "n_anomalies": report.summary["anomalies"],
             "n_events": report.summary["n_events"],
             "threshold": self.parameters.z_score_threshold},
            report.explanation,
            [dict(item.__dict__) for item in report.retrieved],
            raw_rag_report=report,
        )


def create_anomaly_service(
    kind: str, config: AppConfig, *, settings: Settings | None = None,
    template: str | None = None, instruction: AnomalyInstruction | None = None,
    llm_enabled: bool = False,
) -> AnomalyDetectionService:
    """Swap statistical / vector / ML / RAG / proxy-RAG with no caller changes."""
    if kind not in ANOMALY_METHODS:
        raise ValueError(f"Unknown anomaly method: {kind}; choose from {ANOMALY_METHODS}")
    settings = settings or config.anomaly
    if kind in {"statistical", "vector", "ml"}:
        explainer = None
        if llm_enabled:
            explainer = LiteLLMExplainer(config.llm.model, client=create_llm_client(config.llm))
        return _ConventionalService(dataclass_replace(settings, detector=kind,
                                    llm_enabled=settings.llm_enabled or llm_enabled), explainer)
    selected_template = template or ("equity_proxy_basket" if kind == "proxy_rag"
                                      else "equity_prices")
    if instruction is None:
        library = load_instruction_library()
        if selected_template not in library:
            raise ValueError(f"Unknown anomaly instruction template: {selected_template}")
        instruction = library[selected_template].parameters
    if (instruction.proxy_mode != "none") != (kind == "proxy_rag"):
        raise ValueError("The selected RAG template proxy_mode does not match the detector")
    return _RAGService(kind, dataclass_replace(config, anomaly=settings), instruction,
                       selected_template, llm_enabled=llm_enabled)
