"""Pure quantitative research services shared by the research and evaluation pages.

Research is intentionally **not** the governed construction workflow: it does
not publish reconstructed observations or advance any human approval gate.
All numerical calculations are here, never in Streamlit widgets or LLM prompts.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from io import BytesIO
import json
from pathlib import Path
from typing import Any, Iterable, TYPE_CHECKING

import numpy as np
import pandas as pd

from stratflow.config import AppConfig
from stratflow.data import load_csv
from stratflow.gap_filling import create_gap_filler
from stratflow.market_scenarios import MarketScenario, generate_market_case
from stratflow.monitoring import DriftMonitor, MonitoringReport
if TYPE_CHECKING:
    from stratflow.services.anomaly import DetectionResult

RESEARCH_GAP_METHODS = (
    "forward_fill", "linear", "time", "rolling_median", "kalman", "random_forest",
)
RESEARCH_DETECTORS = ("statistical", "ml", "vector", "rag", "proxy_rag")
RESAMPLE_RULES = ("last", "mean", "sum", "compounded_return")


@dataclass(frozen=True)
class ResearchInput:
    """One validated series, optionally carrying known simulated anomaly labels."""

    series: pd.Series
    title: str
    units: str
    known_anomalies: tuple[pd.Timestamp, ...] = ()
    transformed_series: pd.Series | None = None


@dataclass(frozen=True)
class GapComparison:
    """Research-only synthetic gap challenge; originals remain unchanged."""

    original: pd.Series
    masked: pd.Series
    candidates: dict[str, pd.Series]
    metrics: pd.DataFrame
    withheld: pd.Series


@dataclass(frozen=True)
class DetectorComparison:
    """Detector outputs and metrics on the dates each detector scored."""

    results: dict[str, DetectionResult]
    metrics: pd.DataFrame


class ResearchService:
    """Run reproducible, side-effect-free market-data experiments."""

    def __init__(self, config: AppConfig):
        self.config = config

    @staticmethod
    def prepare_input(*, uploaded_csv: bytes | None, scenario: str,
                      title: str = "Uploaded series") -> ResearchInput:
        """Parse uploaded date/value CSV or create an explicitly synthetic scenario."""
        if uploaded_csv is not None:
            series = load_csv(BytesIO(uploaded_csv), allow_missing=True)
            return ResearchInput(series=series, title=title, units="value")
        case: MarketScenario = generate_market_case(scenario, n=450)
        return ResearchInput(case.level, case.title, case.units,
                             case.injected_timestamps, case.observations)

    @staticmethod
    def inject_gaps(series: pd.Series, *, fraction: float, seed: int = 42,
                    evaluation_start: float = 0.20) -> tuple[pd.Series, pd.Series]:
        """Withhold reproducible observed ticks without overwriting natural missingness.

        ``evaluation_start`` keeps initial observations available for causal
        algorithms (historical experiments are not a live-model backtest).
        Returns a copy with gaps and a mask of *only newly withheld* timestamps.
        """
        if not 0 <= fraction <= 0.5:
            raise ValueError("Missing fraction must be between zero and 0.5")
        if not 0 <= evaluation_start < 1:
            raise ValueError("evaluation_start must be in [0, 1)")
        if not isinstance(series, pd.Series) or not isinstance(series.index, pd.DatetimeIndex):
            raise TypeError("Provide a timestamp-indexed pandas Series")
        if series.index.has_duplicates:
            raise ValueError("Duplicate timestamps are not permitted")
        original = pd.to_numeric(series.sort_index(), errors="raise").astype(float)
        if np.isinf(original.to_numpy()).any():
            raise ValueError("Input contains infinite observations")
        available = np.flatnonzero(original.notna().to_numpy())
        eligible = available[(available >= max(1, int(len(original) * evaluation_start)))
                             & (available < len(original) - 1)]
        count = int(round(len(eligible) * fraction))
        chosen = (np.random.default_rng(seed).choice(eligible, size=count, replace=False)
                  if count else np.array([], dtype=int))
        withheld = pd.Series(False, index=original.index, dtype=bool)
        masked = original.copy()
        if len(chosen):
            masked.iloc[chosen] = np.nan
            withheld.iloc[chosen] = True
        return masked, withheld

    def compare_gap_methods(self, series: pd.Series, methods: Iterable[str], *,
                            missing_fraction: float = 0.10,
                            seed: int = 42,
                            allow_lookahead: bool = False) -> GapComparison:
        """Compare approved gap-filling factories on the SAME hidden observations.

        All observed input values must remain unchanged. Per-method errors are
        reported separately, without aborting evaluation of other methods.
        The per-run controlled mask is common to all methods and reproducible.
        """
        options = tuple(dict.fromkeys(methods))
        if not options or any(method not in RESEARCH_GAP_METHODS for method in options):
            raise ValueError(f"Choose valid methods from {RESEARCH_GAP_METHODS}")
        original = pd.to_numeric(series.sort_index(), errors="raise").astype(float)
        masked, withheld = self.inject_gaps(original, fraction=missing_fraction, seed=seed)
        candidates: dict[str, pd.Series] = {}
        metrics: list[dict[str, Any]] = []
        for method in options:
            try:
                config = replace(self.config.gap_filling, enabled=True, method=method,
                                 allow_lookahead=allow_lookahead)
                result = create_gap_filler(config).fill(masked)
                candidates[method] = result.filled.copy()
                comparable = withheld & result.filled.notna()
                error = (result.filled.loc[comparable] - original.loc[comparable]).to_numpy()
                metrics.append({
                    "method": method, "causal": bool(result.causal),
                    "withheld": int(withheld.sum()), "reconstructed": int(comparable.sum()),
                    "unresolved": int(result.n_unresolved),
                    "coverage": float(comparable.sum() / max(1, int(withheld.sum()))),
                    "mae": float(np.abs(error).mean()) if len(error) else np.nan,
                    "rmse": float(np.sqrt(np.mean(error ** 2))) if len(error) else np.nan,
                    "error": "",
                })
            except (ValueError, TypeError, RuntimeError, ImportError) as exc:
                metrics.append({
                    "method": method, "causal": None, "withheld": int(withheld.sum()),
                    "reconstructed": 0, "unresolved": int(masked.isna().sum()),
                    "coverage": 0.0, "mae": np.nan, "rmse": np.nan,
                    "error": str(exc),
                })
        return GapComparison(original, masked, candidates,
                             pd.DataFrame(metrics).set_index("method"), withheld)

    @staticmethod
    def resample(series: pd.Series, *, frequency: str,
                 rule: str) -> pd.Series:
        """Resample explicitly: levels=last, rates=mean, returns=compound.

        Never silently average stock/FX prices as the old research page did.
        ``compounded_return`` expects *decimal simple returns*, not prices.
        """
        if frequency not in {"Original", "W-FRI", "MS", "QS"}:
            raise ValueError("Unsupported research resampling frequency")
        if rule not in RESAMPLE_RULES:
            raise ValueError(f"Unsupported aggregation rule: {rule}")
        if frequency == "Original":
            return series.copy()
        groups = series.resample(frequency)
        if rule == "last":
            return groups.last()
        if rule == "mean":
            return groups.mean()
        if rule == "sum":
            return groups.sum(min_count=1)
        # Explicit compounding of decimal simple returns, with all-empty bins as NaN.
        return groups.apply(lambda x: float(np.prod(1 + x.dropna()) - 1)
                            if x.notna().any() else np.nan)

    def compare_detectors(self, series: pd.Series, methods: Iterable[str]) -> pd.DataFrame:
        """Compare detector flag rates without claiming unlabelled accuracy.

        Identical input is passed to each detector; each algorithm has its own
        monitoring window, so a flag-rate comparison is not an F1 comparison.
        Use ModelEvaluationService.evaluate_detectors for reviewed labels.
        """
        choices = tuple(dict.fromkeys(methods))
        if not choices or any(x not in RESEARCH_DETECTORS for x in choices):
            raise ValueError("Select one or more registered anomaly detectors")
        rows: list[dict[str, Any]] = []
        for method in choices:
            try:
                result = self.detect(series, method)
                rows.append({"method": method, "scored": len(result.data),
                             "flagged": int(result.data["is_anomaly"].sum()),
                             "flag_rate": float(result.data["is_anomaly"].mean()),
                             "threshold": float(result.threshold), "error": ""})
            except (ValueError, TypeError, RuntimeError, ImportError) as exc:
                rows.append({"method": method, "scored": 0, "flagged": np.nan,
                             "flag_rate": np.nan, "threshold": np.nan,
                             "error": str(exc)})
        return pd.DataFrame(rows).set_index("method")

    @staticmethod
    def prepare_detection_input(series: pd.Series, *, transform: str = "raw",
                                repair_missing: bool = False) -> pd.Series:
        """Explicit financial transformations; do not silently discard missing ticks."""
        if transform not in {"raw", "log_returns", "simple_returns", "difference"}:
            raise ValueError("Unsupported detection transformation")
        values = pd.to_numeric(series, errors="raise").astype(float).sort_index()
        if repair_missing:
            values = values.ffill()
        if values.isna().any():
            raise ValueError("Missing values require repair or a complete input series")
        if transform in {"log_returns", "simple_returns"}:
            if (values <= 0).any():
                raise ValueError("Return transforms require strictly positive levels")
            return (np.log(values).diff() if transform == "log_returns"
                    else values.pct_change(fill_method=None)).iloc[1:]
        if transform == "difference":
            return values.diff().iloc[1:]
        return values

    @staticmethod
    def anomaly_templates(kind: str) -> tuple[str, ...]:
        """Show only prompt templates applicable to the selected RAG detector."""
        if kind not in {"rag", "proxy_rag"}:
            return ()
        from stratflow.anomaly_rag.instructions import load_instruction_library
        library = load_instruction_library()
        is_proxy = kind == "proxy_rag"
        return tuple(name for name, item in library.items()
                     if (item.parameters.proxy_mode != "none") == is_proxy)

    @staticmethod
    def parse_proxies(files: Iterable[tuple[str, bytes]]) -> pd.DataFrame:
        """Read named benchmark CSVs into an aligned frame; no implicit filling."""
        datasets: dict[str, pd.Series] = {}
        for name, contents in files:
            identifier = Path(name).stem
            if identifier in datasets:
                raise ValueError(f"Repeated proxy filename: {identifier}")
            datasets[identifier] = load_csv(BytesIO(contents), allow_missing=True)
        if not datasets:
            raise ValueError("At least one benchmark CSV is required")
        return pd.concat(datasets, axis=1)

    def detect(self, series: pd.Series, method: str, *, template: str | None = None,
               proxies: pd.DataFrame | None = None, instruction=None) -> DetectionResult:
        """Call the shared anomaly service factory (also used by Construction)."""
        if method not in RESEARCH_DETECTORS:
            raise ValueError(f"Unknown detector: {method}")
        # The globally selected LiteLLM client is injected through the shared
        # configuration, not reconfigured by individual Streamlit pages.
        detector_settings = replace(self.config.anomaly, llm_enabled=self.config.llm.enabled,
                                    llm_model=self.config.llm.model,
                                    llm_api_base=self.config.llm.api_base,
                                    llm_client_mode=self.config.llm.mode)
        from stratflow.services.anomaly import create_anomaly_service
        return create_anomaly_service(method, self.config, settings=detector_settings,
                                      template=template, instruction=instruction,
                                      llm_enabled=self.config.llm.enabled).analyze(
                                          series, proxies=proxies)


class ModelEvaluationService:
    """Backtest reconstruction, evaluate labelled detectors and monitor input drift."""

    def __init__(self, config: AppConfig):
        self.config = config
        self.research = ResearchService(config)

    def backtest_gap_methods(self, series: pd.Series, methods: Iterable[str], *,
                             missing_fraction: float = 0.10, seed: int = 42,
                             allow_lookahead: bool = False) -> GapComparison:
        """Common-mask reconstruction benchmark; not a leakage-free trading backtest."""
        return self.research.compare_gap_methods(
            series, methods, missing_fraction=missing_fraction,
            seed=seed, allow_lookahead=allow_lookahead,
        )

    def evaluate_detectors(self, series: pd.Series, methods: Iterable[str], *,
                           known_anomalies: Iterable[pd.Timestamp],
                           proxies: pd.DataFrame | None = None) -> DetectorComparison:
        """Precision/recall on scored timestamps only; requires reviewed labels.

        A window/return detection can legitimately lag an injected bad tick;
        compare label alignment and event tolerance before drawing conclusions.
        Failures are explicit table rows and never counted as zero-accuracy models.
        """
        known = set(pd.to_datetime(list(known_anomalies), utc=True))
        if not known:
            raise ValueError("Provide reviewed anomaly dates or use the labelled simulation")
        options = tuple(dict.fromkeys(methods))
        if not options or any(x not in RESEARCH_DETECTORS for x in options):
            raise ValueError("Choose at least one valid detector")
        reports: dict[str, DetectionResult] = {}
        rows: list[dict[str, Any]] = []
        for method in options:
            try:
                report = self.research.detect(series, method, proxies=proxies)
                scored = report.data
                if "is_anomaly" not in scored:
                    raise ValueError("Detector returned no anomaly flags")
                predicted = scored["is_anomaly"].astype(bool).to_numpy()
                truth = scored.index.isin(known)
                tp = int(np.sum(predicted & truth))
                fp = int(np.sum(predicted & ~truth))
                fn = int(np.sum(~predicted & truth))
                tn = int(np.sum(~predicted & ~truth))
                precision = tp / (tp + fp) if tp + fp else 0.0
                recall = tp / (tp + fn) if tp + fn else 0.0
                reports[method] = report
                rows.append({"method": method, "scored": len(scored), "tp": tp,
                             "fp": fp, "fn": fn, "tn": tn, "precision": precision,
                             "recall": recall,
                             "f1": 2 * precision * recall / (precision + recall)
                             if precision + recall else 0.0, "error": ""})
            except (ValueError, TypeError, RuntimeError, ImportError) as exc:
                rows.append({"method": method, "scored": 0, "tp": np.nan,
                             "fp": np.nan, "fn": np.nan, "tn": np.nan,
                             "precision": np.nan, "recall": np.nan, "f1": np.nan,
                             "error": str(exc)})
        return DetectorComparison(reports, pd.DataFrame(rows).set_index("method"))

    def evaluate_drift(self, reference: pd.Series, current: pd.Series) -> MonitoringReport:
        """Delegate PSI, KS and missing-rate monitoring to the canonical monitor."""
        return DriftMonitor(self.config.monitoring).evaluate(reference, current)

    def record_evidence(self, *, series_id: str, original: pd.Series,
                        operation: str, metrics: dict[str, Any]) -> None:
        """Optionally audit model evaluation, without publishing a constructed series."""
        if not series_id or not operation.startswith("evaluation_"):
            raise ValueError("Provide a series ID and evaluation_* operation name")
        from stratflow.db.factory import create_db_store
        with create_db_store(self.config.database) as store:
            # Audit series IDs are immutable. Never silently rewrite a source
            # referenced by earlier evaluation evidence.
            store.insert_series(series_id, original)
            store.record_operation(series_id, operation, metrics)

    def record_result(self, *, series_id: str, original: pd.Series, result_kind: str,
                      report: GapComparison | DetectorComparison | MonitoringReport) -> None:
        """Save optional evaluation evidence with no approval or publication action.

        The source series is stored under a reviewer-chosen evaluation ID; the
        recorded operation is audit-only and not a constructed or approved price.
        DataFrames are serialised into JSON-safe scalar structures.
        """
        kinds = {"gap": GapComparison, "detector": DetectorComparison,
                 "drift": MonitoringReport}
        if result_kind not in kinds or not isinstance(report, kinds[result_kind]):
            raise ValueError("Evaluation kind and report type must match")
        if result_kind == "drift":
            evidence = {"metrics": report.metrics, "warnings": list(report.warnings)}
        else:
            evidence = {"metrics": json.loads(report.metrics.to_json(orient="index"))}
        self.record_evidence(series_id=series_id, original=original,
                             operation=f"evaluation_{result_kind}", metrics=evidence)

    @staticmethod
    def read_labels_csv(content: bytes) -> tuple[pd.Timestamp, ...]:
        """Parse an uploaded CSV containing a `date` column of reviewed events."""
        labels = pd.read_csv(BytesIO(content))
        if "date" not in labels:
            raise ValueError("Label CSV requires a date column")
        dates = pd.to_datetime(labels["date"], errors="raise", utc=True)
        if dates.isna().any():
            raise ValueError("Ground-truth anomaly labels contain missing dates")
        return tuple(dates)
