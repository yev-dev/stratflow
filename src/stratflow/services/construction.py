"""Reusable construction service: inject/repair gaps, contract, screen anomalies."""

from dataclasses import dataclass, replace
from typing import Any

from stratflow.agents.react import ConstructionContextBuilder, ContextReport

import numpy as np
import pandas as pd

from stratflow.config import AppConfig, GapFillingSettings
from stratflow.gap_filling import create_gap_filler

from .anomaly import DetectionResult, create_anomaly_service


@dataclass(frozen=True)
class ConstructionResult:
    original: pd.Series
    with_gaps: pd.Series
    repaired: pd.Series
    contracted: pd.Series
    metrics: dict[str, Any]
    detection: DetectionResult | None = None
    context: ContextReport | None = None


@dataclass(frozen=True)
class BatchConstructionResult:
    source_frame: pd.DataFrame
    results: dict[str, ConstructionResult]


class TimeSeriesConstructionService:
    """The construction pipeline used by UI, notebooks or Python batch callers.

    Detection is advisory and never mutates the repaired or contracted values.
    """

    def __init__(self, config: AppConfig):
        self.config = config

    def run(self, series: pd.Series, *, gap_method: str = "forward_fill",
            allow_lookahead: bool = False, inject_missing_fraction: float = 0,
            frequency: str = "Original", anomaly_method: str | None = None,
            anomaly_template: str | None = None,
            proxies: pd.DataFrame | None = None, seed: int = 2026,
            rl_anomaly_method: str | None = None, rl_policy_path: str | None = None,
            context_prompt: str | None = None,
            context_builder: ConstructionContextBuilder | None = None,
            context_tools: tuple[str, ...] | None = None) -> ConstructionResult:
        if gap_method == "rl" and not self.config.construction.rl_enabled:
            raise ValueError("RL construction is disabled in the active configuration profile")
        if anomaly_method is not None and not self.config.construction.anomaly_enabled:
            raise ValueError("Construction anomaly screening is disabled")
        requested_detectors = {anomaly_method,
                               (rl_anomaly_method or self.config.rl.anomaly_method)
                               if gap_method == "rl" else None}
        if not self.config.construction.rag_anomaly_enabled and requested_detectors & {"rag", "proxy_rag"}:
            raise ValueError("RAG anomaly features are disabled; select statistical, ML or vector")
        if not 0 <= inject_missing_fraction <= 0.30:
            raise ValueError("Simulated missing fraction must be between 0 and 0.30")
        if frequency not in ("Original", "Weekly (Friday)", "Monthly (start)"):
            raise ValueError("Unknown contraction frequency")
        if not isinstance(series, pd.Series) or not isinstance(series.index, pd.DatetimeIndex):
            raise TypeError("Construction requires a numeric, timestamp-indexed series")
        rng = np.random.default_rng(seed)
        original = series.copy()
        missing = original.copy()
        candidates = np.flatnonzero(original.notna().to_numpy())
        candidates = candidates[(candidates >= (32 if gap_method == "rl" else 1))
                                & (candidates < len(original) - 1)]
        count = int(len(candidates) * inject_missing_fraction)
        if count:
            missing.iloc[rng.choice(candidates, size=count, replace=False)] = np.nan
        extra_metrics: dict[str, Any] = {}
        if gap_method == "rl":
            from stratflow.gap_filling.base import GapFillResult
            from stratflow.rl import FeatureBuilder, GapSelectionEnvironment, LinUCBPolicy
            from stratflow.rl.inference import construct_with_policy

            if allow_lookahead:
                raise ValueError("RL construction requires causal mode; train a causal policy")
            policy = LinUCBPolicy.load(rl_policy_path or self.config.rl.policy_path)
            env = GapSelectionEnvironment(self.config, retrospective=False)
            if set(policy.actions) != set(env.actions):
                raise ValueError("Policy actions are incompatible with causal construction")
            builder = FeatureBuilder(self.config,
                anomaly_method=rl_anomaly_method or self.config.rl.anomaly_method,
                proxies=proxies)
            reconstruction = construct_with_policy(missing, policy, builder, env)
            repaired = reconstruction.series
            result = GapFillResult(original=missing, filled=repaired,
                                   missing_mask=missing.isna(), method="rl", causal=True)
            extra_metrics = {"rl_detector": builder.anomaly_method,
                             "rl_decisions": [{"start": str(row.start),
                                               "length": int(row.length),
                                               "action": row.action}
                                              for row in reconstruction.decisions.itertuples()]}
        else:
            fill_cfg: GapFillingSettings = replace(
                self.config.gap_filling, enabled=True, method=gap_method,
                allow_lookahead=allow_lookahead,
            )
            result = create_gap_filler(fill_cfg).fill(missing)
            repaired = result.filled
        if result.n_unresolved:
            raise ValueError("Some construction gaps were unresolved; review before screening")
        interval = {"Weekly (Friday)": "W-FRI", "Monthly (start)": "MS"}.get(frequency)
        contracted = repaired.resample(interval).mean() if interval else repaired
        measured = result.missing_mask & repaired.notna() & original.notna()
        absolute = (repaired[measured] - original[measured]).abs()
        metrics: dict[str, Any] = {
            "method": gap_method, "causal": result.causal,
            "missing": int(result.missing_mask.sum()),
            "filled": result.n_filled, "unresolved": result.n_unresolved,
            "MAE": float(absolute.mean()) if len(absolute) else None,
            "RMSE": (float(np.sqrt(np.mean(absolute.to_numpy() ** 2)))
                     if len(absolute) else None),
            "output_observations": len(contracted),
            **extra_metrics,
        }
        detection = None
        if anomaly_method is not None:
            detection = create_anomaly_service(
                anomaly_method, self.config, template=anomaly_template,
            ).analyze(repaired, proxies=proxies if anomaly_method == "proxy_rag" else None)
        context = None
        if context_prompt:
            context = (context_builder or ConstructionContextBuilder(self.config)).run(
                context_prompt, series=repaired, related=proxies,
                anomaly_summary=detection.summary if detection else None,
                allowed_tools=context_tools)
        return ConstructionResult(original, missing, repaired, contracted,
                                  metrics, detection, context)

    def run_many(self, frame: pd.DataFrame, *, targets: list[str] | None = None,
                 proxies: list[str] | None = None, **kwargs) -> BatchConstructionResult:
        """Construct one or many aligned assets without changing original source values.

        Other series may provide optional benchmark context; one run is recorded
        for each target and no value is silently propagated across asset columns.
        """
        if not isinstance(frame, pd.DataFrame) or not isinstance(frame.index, pd.DatetimeIndex):
            raise TypeError("Multiple input series require a DatetimeIndex DataFrame")
        if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
            raise ValueError("Timestamps must be unique and sorted")
        chosen = targets or list(frame.columns)
        if not chosen or any(name not in frame.columns for name in chosen):
            raise ValueError("Select valid target asset columns")
        benchmarks = proxies or []
        if any(name not in frame.columns for name in benchmarks):
            raise ValueError("Unknown benchmark in proxy selection")
        results = {}
        for name in chosen:
            raw = frame[name]
            first, last = raw.first_valid_index(), raw.last_valid_index()
            if first is None:
                raise ValueError(f"{name}: no available data to construct")
            # Outside an instrument's observation life there is no genuine
            # missing tick to impute. Keep that interval absent, not filled.
            valid_life = raw.loc[first:last].rename(name)
            related = frame.loc[valid_life.index, benchmarks].copy() if benchmarks else None
            if related is not None and name in related.columns:
                related = related.drop(columns=[name])
            results[name] = self.run(valid_life, proxies=related, **kwargs)
        return BatchConstructionResult(source_frame=frame.copy(), results=results)

