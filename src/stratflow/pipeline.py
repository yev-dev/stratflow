"""LangGraph orchestration for causal evaluation and optional LLM explanation."""

from dataclasses import dataclass, replace
from typing import Any, TypedDict

import numpy as np
import pandas as pd
from langgraph.graph import END, START, StateGraph

from stratflow.config import GapFillingSettings, Settings
from stratflow.data import validate_series
from stratflow.detectors.base import AnomalyDetector
from stratflow.detectors.factory import create_detector
from stratflow.explainers import Explainer, LiteLLMExplainer, TemplateExplainer
from stratflow.visualization.embedding_3d import EmbeddingProjection3D, project_embeddings_3d


@dataclass(frozen=True)
class AnalysisReport:
    data: pd.DataFrame
    threshold: float
    summary: dict[str, Any]
    explanation: str = ""
    nearest_patterns: list[dict[str, Any]] | None = None
    embedding_projection: EmbeddingProjection3D | None = None


class GraphState(TypedDict, total=False):
    series: pd.Series
    reference: pd.Series
    calibration: pd.Series
    monitoring: pd.Series
    detector_obj: AnomalyDetector
    threshold: float
    report: AnalysisReport
    gap_metadata: dict[str, Any]


class AnomalyPipeline:
    def __init__(self, settings: Settings | None = None, explainer: Explainer | None = None):
        self.settings = settings or Settings()
        self._explainer = explainer
        self.graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(GraphState)
        graph.add_node("validate", self._validate)
        graph.add_node("chronological_split", self._split)
        graph.add_node("fit_detector", self._fit)
        graph.add_node("calibrate_threshold", self._calibrate)
        graph.add_node("score_monitoring", self._score)
        graph.add_node("template_explanation", self._basic_explanation)
        graph.add_node("llm_explanation", self._llm_explanation)
        graph.add_edge(START, "validate")
        graph.add_edge("validate", "chronological_split")
        graph.add_edge("chronological_split", "fit_detector")
        graph.add_edge("fit_detector", "calibrate_threshold")
        graph.add_edge("calibrate_threshold", "score_monitoring")
        graph.add_conditional_edges(
            "score_monitoring",
            lambda _: "llm" if self.settings.llm_enabled else "template",
            {"llm": "llm_explanation", "template": "template_explanation"},
        )
        graph.add_edge("template_explanation", END)
        graph.add_edge("llm_explanation", END)
        return graph.compile()

    def analyze(self, series: pd.Series) -> AnalysisReport:
        return self.graph.invoke({"series": series})["report"]

    def _validate(self, state: GraphState) -> dict[str, Any]:
        series = state["series"]
        gap_metadata: dict[str, Any] = {"n_filled": 0, "method": None}
        if self.settings.gap_fill_enabled and series.isna().any():
            from stratflow.gap_filling import create_gap_filler
            filler = create_gap_filler(GapFillingSettings(
                enabled=True, method=self.settings.gap_method,
                allow_lookahead=self.settings.gap_allow_lookahead,
            ))
            result = filler.fill(series)
            if result.n_unresolved:
                raise ValueError(
                    f"{result.n_unresolved} gaps could not be filled; leading "
                    "missing values require an earlier observation"
                )
            series = result.filled
            gap_metadata = {"n_filled": result.n_filled, "method": result.method}
        series = validate_series(series)
        required = max(100, self.settings.window_size * 4)
        if len(series) < required:
            raise ValueError(f"At least {required} observations required")
        return {"series": series, "gap_metadata": gap_metadata}

    def _split(self, state: GraphState) -> dict[str, Any]:
        series = state["series"]
        n_train = int(len(series) * self.settings.train_fraction)
        n_calibration = int(len(series) * self.settings.calibration_fraction)
        reference = series.iloc[:n_train]
        calibration = series.iloc[n_train:n_train + n_calibration]
        monitoring = series.iloc[n_train + n_calibration:]
        if len(reference) < self.settings.window_size + self.settings.neighbors:
            raise ValueError("Training segment too short for requested vector settings")
        if not len(calibration) or not len(monitoring):
            raise ValueError("Split produced an empty calibration or monitoring segment")
        return {"reference": reference, "calibration": calibration,
                "monitoring": monitoring}

    def _fit(self, state: GraphState) -> dict[str, Any]:
        detector = create_detector(self.settings).fit(state["reference"])
        return {"detector_obj": detector}

    def _calibrate(self, state: GraphState) -> dict[str, Any]:
        scores = state["detector_obj"].score(state["calibration"],
                                              context=state["reference"])
        if not np.isfinite(scores.to_numpy()).all():
            raise ValueError("Non-finite calibration scores")
        threshold = float(np.quantile(scores, 1 - self.settings.contamination))
        return {"threshold": threshold}

    def _score(self, state: GraphState) -> dict[str, Any]:
        detector = state["detector_obj"]
        monitored = state["monitoring"]
        context = pd.concat([state["reference"], state["calibration"]])
        scores = detector.score(monitored, context=context)
        flags = scores > state["threshold"]
        event_starts = flags & ~flags.shift(fill_value=False)
        event_numbers = event_starts.cumsum().where(flags)
        df = pd.DataFrame({"value": monitored, "score": scores,
                           "is_anomaly": flags.astype(bool),
                           "event_id": event_numbers.astype("Int64")})
        anomalies = df[df["is_anomaly"]].sort_values("score", ascending=False)
        events: list[dict[str, Any]] = []
        for number, group in df[df["is_anomaly"]].groupby("event_id"):
            peak_time = group["score"].idxmax()
            events.append({
                "event_id": int(number), "start": group.index[0].isoformat(),
                "end": group.index[-1].isoformat(),
                "anomalous_windows": len(group), "peak_time": peak_time.isoformat(),
                "peak_score": float(group["score"].max()),
            })
        top = [
            {"timestamp": ts.isoformat(), "value": float(row["value"]),
             "score": float(row["score"])}
            for ts, row in anomalies.head(8).iterrows()
        ]
        examples: list[dict[str, Any]] = []
        for ts in anomalies.head(3).index:
            for neighbor in detector.similar_patterns(ts)[:3]:
                examples.append({"anomaly_timestamp": ts.isoformat(),
                                 "historical_period": neighbor.metadata.get("end", ""),
                                 "distance": round(neighbor.distance, 4)})
        summary = {
            "detector": self.settings.detector,
            "n_reference": len(state["reference"]),
            "n_calibration": len(state["calibration"]),
            "n_monitoring": len(monitored),
            "n_anomalies": int(flags.sum()),
            "n_events": len(events),
            "threshold": state["threshold"],
            "max_score": float(scores.max()),
            "top_anomalies": top,
            "events": events,
            "similar_historical_periods": examples,
            "gap_filling": state.get("gap_metadata", {"n_filled": 0, "method": None}),
        }
        projection = None
        from stratflow.detectors.vector import VectorSimilarityDetector

        if isinstance(detector, VectorSimilarityDetector):
            projection = project_embeddings_3d(
                detector.reference_vectors, detector.monitoring_vectors,
                flags.to_numpy(), [ts.isoformat() for ts in monitored.index],
                neighbors=self.settings.neighbors,
            )
        return {"report": AnalysisReport(data=df, threshold=state["threshold"],
                                          summary=summary, nearest_patterns=examples,
                                          embedding_projection=projection)}

    def _basic_explanation(self, state: GraphState) -> dict[str, Any]:
        report = state["report"]
        explainer = self._explainer or TemplateExplainer()
        return {"report": replace(report, explanation=explainer.explain(report.summary))}

    def _llm_explanation(self, state: GraphState) -> dict[str, Any]:
        report = state["report"]
        explainer = self._explainer or LiteLLMExplainer(
            model=self.settings.llm_model, api_base=self.settings.llm_api_base,
            mode=self.settings.llm_client_mode,
            max_context_chars=self.settings.llm_max_context_chars,
            batch_context_chars=self.settings.llm_batch_context_chars,
        )
        try:
            explanation = explainer.explain(report.summary)
        except Exception as exc:  # noqa: BLE001 - external LLM failure must not block scoring
            explanation = (TemplateExplainer().explain(report.summary)
                           + f" LLM was unavailable ({type(exc).__name__}); scores are unaffected.")
        return {"report": replace(report, explanation=explanation)}

