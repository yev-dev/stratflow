"""Persisted, two-approval market time-series construction workflow.

Each operation is independent of Streamlit and can run in Jupyter, a batch
script, or an HTTP service. Raw price arrays are NEVER sent to an LLM.

Stages:
    awaiting_source_selection -> awaiting_gap_fill ->
    awaiting_final_approval -> approved
                               -> awaiting_gap_fill (on rejection)

Selection combines multiple sources by explicit priority, never by averaging.
Only reviewed final proposals become approved output. Every intermediate
series, quality metric and reviewer event is stored through DBStore.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping
from uuid import uuid4

import numpy as np
import pandas as pd

from stratflow.config import AppConfig
from stratflow.db.base import DBStore
from stratflow.db.factory import create_db_store
from stratflow.clients.llm import LLMClient
from stratflow.services.stage_plans import actions
from stratflow.services.construction_llm import ConstructionLLMStageWorkflow, StageAdvice
from stratflow.services.construction_prompts import stage_agents
from stratflow.services.construction_prompts import ConstructionPlan


@dataclass(frozen=True)
class CandidateQuality:
    source: str
    observations: int
    valid: int
    missing: int
    missing_rate: float
    flat_return_rate: float
    anomalies: int | None
    anomaly_rate: float | None
    anomaly_status: str
    quality_score: float

    def to_dict(self) -> dict[str, Any]:
        return vars(self).copy()


def _returns(series: pd.Series) -> pd.Series:
    """Use returns to screen prices, but differences for signed level series."""
    if (series.dropna() > 0).all():
        out = series.pct_change(fill_method=None)
    else:
        out = series.diff()
    return out.replace([np.inf, -np.inf], np.nan).dropna()


def _as_clean_series(values: pd.Series, name: str) -> pd.Series:
    if not isinstance(values, pd.Series) or not isinstance(values.index, pd.DatetimeIndex):
        raise TypeError(f"{name}: expected Series with DatetimeIndex")
    if values.index.has_duplicates:
        raise ValueError(f"{name}: duplicate timestamps are not allowed")
    cleaned = pd.to_numeric(values, errors="raise").astype(float).sort_index()
    if np.isinf(cleaned.to_numpy()).any() or cleaned.dropna().empty:
        raise ValueError(f"{name}: infinite or entirely missing values")
    if cleaned.index.tz is None:
        cleaned.index = cleaned.index.tz_localize("UTC")
    else:
        cleaned.index = cleaned.index.tz_convert("UTC")
    return cleaned.rename(name)


class ConstructionWorkflowService:
    """A resumable SQLite-backed service; instantiate afresh in notebooks/UI.

    Construction uses only DBStore's interface. Future PostgreSQL adapters can
    implement these same methods without changing the workflow service.
    """

    def __init__(self, config: AppConfig, store: DBStore | None = None, *,
                 llm_client: LLMClient | None = None, use_langgraph: bool = True):
        self.config = config
        self._llm_client = llm_client
        self._use_langgraph = use_langgraph
        self.store = store if store is not None else create_db_store(config.database)
        self._owns_store = store is None

    def close(self) -> None:
        if self._owns_store:
            self.store.close()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()

    def get(self, run_id: str) -> dict[str, Any]:
        return self.store.get_construction_run(run_id)

    def list_runs(self) -> list[dict[str, Any]]:
        return self.store.list_construction_runs()

    def llm_guidance(self, run_id: str, *, stage: str, instruction: str = "") -> StageAdvice:
        """Run selected model inside the bounded ReAct graph and persist its advice.

        The model receives numeric quality aggregates only. This method does not
        approve vendors, choose a repair automatically or modify series values.
        """
        run = self.get(run_id)
        advisor = ConstructionLLMStageWorkflow(
            self.config, llm_client=self._llm_client, use_graph=self._use_langgraph)
        metrics = None
        if stage == "gap_filling":
            baseline = self.store.select_series(run["state"]["merged_series_id"])
            missing = baseline.isna()
            runs = (missing != missing.shift(fill_value=False)).cumsum()
            changes = _returns(baseline)
            metrics = {
                "observations": int(len(baseline)),
                "missing_count": int(missing.sum()),
                "max_consecutive_gap": int(missing.groupby(runs).sum().max()) if len(missing) else 0,
                "return_volatility": (float(changes.std()) if len(changes) > 1 else None),
                "previous_observations_are_preserved": True,
            }
        from stratflow.llm_agents.catalogue import AgentCatalogue
        agent = run["state"].get("stage_agents", {}).get(stage, run["state"].get("agent_id", "anomaly_detection"))
        specialist = AgentCatalogue().agents[agent]
        advice = advisor.run(run, stage=stage, user_instruction=specialist.profile + "\n" + instruction,
                             numeric_metrics=metrics)
        state = dict(run["state"])
        all_advice = dict(state.get("llm_guidance") or {})
        all_advice[stage] = advice.to_dict()
        state["llm_guidance"] = all_advice
        self.store.record_construction_reasoning(
            run_id, stage, mode="llm", agent=agent,
            model=advice.model, recommendation=advice.recommendation,
            explanation=advice.rationale,
            evidence={"provider_calls": list(advice.calls), "risk_flags": list(advice.risk_flags), "confidence": advice.confidence,
                      "tools": list(advice.tool_names), "next_stage": advice.next_stage,
                      "human_action": advice.human_action,
                      "normalized_response": advice.to_dict(),
                       "provider_summary": next((str(call.get("reasoning_summary") or "")
                                                for call in reversed(advice.calls)
                                                if call.get("reasoning_summary")), ""),
                      "read_only": True, "hidden_chain_of_thought_stored": False})
        self.store.transition_construction_run(
            run_id, run["stage"], run["stage"], state,
            actor=f"llm:{advice.provider}", event=f"llm_{stage}_recommendation",
            details={**advice.to_dict(), "read_only": True, "human_approval_required": True},
        )
        return advice

    def candidate_quality(self, series: pd.Series, *, source: str,
                          anomaly_method: str = "statistical",
                          asset_class: str = "EQUITY") -> tuple[CandidateQuality, pd.Series]:
        if anomaly_method in {"rag", "proxy_rag"} and not self.config.construction.rag_anomaly_enabled:
            raise ValueError("RAG anomaly detection is disabled by configuration")
        if not self.config.construction.anomaly_enabled:
            raise ValueError("Anomaly screening is disabled by configuration")
        n = len(series)
        missing = int(series.isna().sum())
        changes = _returns(series)
        stale = float((changes.abs() < 1e-12).mean()) if len(changes) else 0.0
        anomalies: int | None = None
        rate: float | None = None
        score = pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
        status = "insufficient_history"
        # A result from too little calibration data is misleading; mark explicitly.
        min_samples = max(75, self.config.anomaly.window_size * 3)
        if len(changes) >= min_samples:
            if anomaly_method == "proxy_rag":
                raise ValueError("Proxy-RAG screening requires explicit proxy series; not a source QA default")
            try:
                if anomaly_method in {"statistical", "ml", "vector"}:
                    from dataclasses import replace
                    settings = replace(self.config.anomaly, detector=anomaly_method)
                    if anomaly_method == "statistical":
                        from stratflow.detectors.statistical import RollingZScoreDetector
                        detector = RollingZScoreDetector(window_size=settings.window_size)
                    elif anomaly_method == "ml":
                        from stratflow.detectors.ml import MLWindowDetector
                        detector = MLWindowDetector(window_size=settings.window_size,
                                                    algorithm=settings.ml_algorithm)
                    else:
                        from stratflow.detectors.factory import create_detector
                        detector = create_detector(settings)
                    cut = int(len(changes) * settings.train_fraction)
                    cal_end = int(len(changes) * (settings.train_fraction +
                                                 settings.calibration_fraction))
                    reference, calibration, monitoring = (
                        changes.iloc[:cut], changes.iloc[cut:cal_end], changes.iloc[cal_end:])
                    detector.fit(reference)
                    calib = detector.score(calibration, reference)
                    future = detector.score(monitoring, pd.concat([reference, calibration]))
                    threshold = float(calib.quantile(1 - settings.contamination))
                    score = pd.concat([calib, future]).sort_index().rename("score")
                    anomaly_flags = (score > threshold).fillna(False)
                    anomalies = int(anomaly_flags.sum())
                    rate = float(anomaly_flags.mean())
                    status = "completed"
                else:
                    from stratflow.services.anomaly import create_anomaly_service
                    result = create_anomaly_service(anomaly_method, self.config,
                                                     llm_enabled=False).analyze(changes)
                    flags = result.data["is_anomaly"].fillna(False).astype(bool)
                    anomalies = int(flags.sum())
                    rate = float(flags.mean())
                    if "score" in result.data:
                        score = result.data["score"].astype(float).rename("score")
                    status = "completed"
            except (ValueError, RuntimeError) as exc:
                status = "failed: " + str(exc)[:180]
        # Transparent heuristic for candidate ordering, not a validation claim.
        weights = self.config.construction.asset_quality_weights.get(asset_class,
            self.config.construction.asset_quality_weights["EQUITY"])
        ranking_penalty = (weights["missing"] * (missing / n) +
                           weights["stale"] * stale + weights["anomaly"] * (rate or 0.0))
        quality = CandidateQuality(
            source=source, observations=n, valid=n - missing, missing=missing,
            missing_rate=round(missing / n, 6), flat_return_rate=round(stale, 6),
            anomalies=anomalies, anomaly_rate=round(rate, 6) if rate is not None else None,
            anomaly_status=status, quality_score=round(100 * max(0, 1 - ranking_penalty), 3),
        )
        return quality, score

    def create_run(self, asset: str, sources: Mapping[str, pd.Series], *,
                   anomaly_method: str = "statistical", mode: str = "deterministic",
                   asset_class: str = "EQUITY", agent_id: str = "anomaly_detection",
                   prompt_id: str = "", rendered_instruction: str = "",
                   plan: ConstructionPlan | None = None, description: str = "") -> str:
        if mode not in {"deterministic", "llm", "rl"}:
            raise ValueError("Workflow mode must be deterministic, llm or rl")
        if mode == "rl" and not self.config.construction.rl_enabled:
            raise ValueError("RL workflow is disabled in this profile")
        if mode == "llm" and not (self.config.llm.enabled and self.config.construction.llm_context_enabled):
            raise ValueError("Enable the selected LiteLLM model before running LLM mode")
        if not asset or not asset.strip() or not 1 <= len(sources) <= 30:
            raise ValueError("Specify an asset and 1-30 named source candidates")
        if anomaly_method not in {"statistical", "ml", "vector", "rag"}:
            raise ValueError("Candidate screening supports statistical, ML, vector or RAG models")
        if anomaly_method not in actions("screening"):
            raise ValueError("This screening action is disabled in construction_actions.yaml")
        description = description.strip()
        if len(description) > 500:
            raise ValueError("Workflow description must contain at most 500 characters")
        # Validate and score everything before creating a durable run, so
        # malformed input cannot leave a partially imported workflow.
        prepared = []
        for source, raw in sources.items():
            if not source or "/" in source or "\\" in source:
                raise ValueError("Vendor names must be non-empty and cannot contain path separators")
            series = _as_clean_series(raw, source)
            quality, anomaly_scores = self.candidate_quality(
                series, source=source, anomaly_method=anomaly_method,
                asset_class=asset_class)
            prepared.append((source, series, quality, anomaly_scores))
        run_id = uuid4().hex
        self.store.create_construction_run(run_id, asset, {
            "stage": "awaiting_source_selection",
            "anomaly_method": anomaly_method,
            "selected_sources": [],
            "recommended_source": None,
            "workflow_mode": mode,
            "asset_class": asset_class,
            "agent_id": agent_id,
            "stage_agents": stage_agents(mode, agent_id),
            "prompt_id": prompt_id,
            "instruction": rendered_instruction[:3000],
            "description": description,
            "plan": (plan or ConstructionPlan()).as_dict(),
        })
        ranked: list[tuple[str, float]] = []
        for source, series, quality, anomaly_scores in prepared:
            series_id = f"construction/{run_id}/raw/{source}"
            self.store.insert_series(series_id, series)
            score_id = None
            if not anomaly_scores.empty:
                score_id = f"construction/{run_id}/scores/{source}"
                self.store.insert_series(score_id, anomaly_scores)
            self.store.add_construction_candidate(
                run_id, source, series_id, quality.to_dict(), score_series_id=score_id)
            ranked.append((source, quality.quality_score))
        best = sorted(ranked, key=lambda item: (-item[1], item[0]))[0][0]
        run = self.get(run_id)
        state = {**run["state"], "stage": "awaiting_source_selection", "recommended_source": best}
        # Persist recommendation as an audit event without changing the review stage.
        self.store.transition_construction_run(
            run_id, "awaiting_source_selection", "awaiting_source_selection", state,
            actor="system", event="quality_screening_complete", details={"recommended_source": best})
        return run_id

    def approve_sources(self, run_id: str, sources: list[str], *,
                        actor: str, comment: str = "", scheduled=None,
                        override_requested: bool = False,
                        suggested_value: str = "", selected_value: str = "",
                        override_rationale: str = "") -> pd.Series:
        run = self.get(run_id)
        if run["stage"] != "awaiting_source_selection":
            raise ValueError("Source review is not currently open")
        available = {row["source"]: row["series_id"] for row in run["candidates"]}
        if not sources or len(set(sources)) != len(sources) or any(x not in available for x in sources):
            raise ValueError("Select one or more unique, registered source names")
        if scheduled is None and "priority" not in actions("source_selection"):
            best = max(run["candidates"], key=lambda row: row["quality"]["quality_score"])
            if sources != [best["source"]]:
                raise ValueError("The enabled source action requires the highest quality source")
        if scheduled is not None:
            merged, assigned = scheduled
            provenance = [(ts.isoformat(), assigned.loc[ts]) for ts in merged.dropna().index]
        else:
            # LEFT priority always wins; fallback only on missing source observations.
            chosen = [self.store.select_series(available[s]).rename(s) for s in sources]
            aligned = pd.concat(chosen, axis=1, join="outer").sort_index()
            merged = aligned.bfill(axis=1).iloc[:, 0].astype(float).rename(run["asset"])
            # Outside a source's actual observed lifespan there may be no valid price.
            first, last = merged.first_valid_index(), merged.last_valid_index()
            if first is None:
                raise ValueError("Selected sources contain no available values")
            merged = merged.loc[first:last]
            provenance = []
            for timestamp in merged.index:
                for source in sources:
                    if pd.notna(aligned.loc[timestamp, source]):
                        provenance.append((pd.Timestamp(timestamp).isoformat(), source))
                        break
        merged_id = f"construction/{run_id}/selected"
        self.store.insert_series(merged_id, merged, replace=True)
        self.store.put_construction_lineage(run_id, provenance)
        state = {
            **run["state"], "stage": "awaiting_gap_fill",
            "selected_sources": list(sources), "merged_series_id": merged_id,
        }
        self.store.transition_construction_run(
            run_id, "awaiting_source_selection", "awaiting_gap_fill", state,
            actor=actor, event="source_selection_approved",
            details={"priority_sources": sources, "comment": comment,
                     "override_requested": override_requested,
                     "suggested_value": suggested_value,
                     "selected_value": selected_value or ",".join(sources),
                     "override_rationale": override_rationale,
                     "provenance_rows": len(provenance), "selection_rule": "dated_plan" if scheduled is not None else "first_non_null",
                     "llm_suggested_source": (run["state"].get("llm_guidance") or {}).get(
                         "source_selection", {}).get("recommendation") },
        )
        return merged

    def attach_proxy(self, run_id: str, proxy: pd.Series, *, name: str,
                     actor: str = "analyst") -> str:
        """Persist a reviewer-supplied proxy separately from vendor candidates.

        The proxy never participates in source QA/ranking. It is only read when
        the reviewer explicitly chooses a proxy gap-filling methodology.
        """
        run = self.get(run_id)
        if run["stage"] not in {"awaiting_source_selection", "awaiting_gap_fill"}:
            raise ValueError("A proxy can only be attached before candidate construction")
        cleaned = _as_clean_series(proxy, name)
        proxy_id = f"construction/{run_id}/proxy"
        self.store.insert_series(proxy_id, cleaned, replace=True)
        state = {**run["state"], "proxy_series_id": proxy_id, "proxy_name": name}
        self.store.transition_construction_run(
            run_id, run["stage"], run["stage"], state,
            actor=actor, event="proxy_dataset_attached",
            details={"proxy_id": proxy_id, "proxy_name": name,
                     "observations": len(cleaned), "non_null": int(cleaned.notna().sum())})
        return proxy_id

    def build_candidate(self, run_id: str, *, method: str = "forward_fill",
                         anomaly_method: str | None = None, allow_lookahead: bool = False,
                         rl_policy_path: str | None = None, scheduled=None,
                         override_requested: bool = False,
                         suggested_value: str = "", override_rationale: str = "") -> dict[str, Any]:
        run = self.get(run_id)
        if run["stage"] != "awaiting_gap_fill":
            raise ValueError("Approve source selection before constructing a candidate")
        if method == "rl" and not self.config.construction.rl_enabled:
            raise ValueError("RL/agent-controlled construction is disabled")
        if method == "rl" and allow_lookahead:
            raise ValueError("RL construction is causal and cannot enable look-ahead")
        if scheduled is None and method not in actions("gap_filling"):
            raise ValueError("This gap methodology is disabled in construction_actions.yaml")
        if anomaly_method and anomaly_method not in actions("screening"):
            raise ValueError("This screening action is disabled in construction_actions.yaml")
        baseline = self.store.select_series(run["state"]["merged_series_id"])
        proxy = None
        if method.startswith("proxy_"):
            if not run["state"].get("proxy_series_id"):
                raise ValueError("Upload or attach an approved proxy before proxy gap filling")
            proxy = self.store.select_series(run["state"]["proxy_series_id"])
        if scheduled is not None:
            output = scheduled
            method_metrics = {"method": method, "filled": int(baseline.isna().sum()), "unresolved": 0}
        elif method == "rl":
            from stratflow.services.construction import TimeSeriesConstructionService
            construction = TimeSeriesConstructionService(self.config).run(
                baseline, gap_method="rl", allow_lookahead=False,
                rl_policy_path=rl_policy_path, inject_missing_fraction=0.0)
            output = construction.repaired
            method_metrics = construction.metrics
        else:
            from dataclasses import replace
            from stratflow.gap_filling import create_gap_filler
            settings = replace(self.config.gap_filling, enabled=True,
                               method=method, allow_lookahead=allow_lookahead)
            filled = create_gap_filler(settings, proxy=proxy).fill(baseline)
            output = filled.filled
            if filled.n_unresolved:
                raise ValueError("Unresolved missing observations; select another method or review")
            method_metrics = {"filled": filled.n_filled,
                              "unresolved": filled.n_unresolved,
                              "causal": filled.causal, "method": method}
        if anomaly_method is not None:
            # Post-repair validation remains numeric-only. A flagged tick is
            # evidence for review, never permission to overwrite a value.
            q, _ = self.candidate_quality(output, source="repaired",
                                          anomaly_method=anomaly_method,
                                          asset_class=run["state"].get("asset_class", "EQUITY"))
            method_metrics["post_repair_anomaly_quality"] = q.to_dict()
        candidate_id = f"construction/{run_id}/proposed"
        self.store.insert_series(candidate_id, output, replace=True)
        comparison = self._comparison_statistics(baseline, output)
        state = {**run["state"], "stage": "awaiting_final_approval",
                 "proposed_series_id": candidate_id, "gap_method": method,
                 "allow_lookahead": allow_lookahead,
                 "comparison": comparison,
                 "construction_metrics": method_metrics,
                 "proposal_proxy_id": run["state"].get("proxy_series_id") if proxy is not None else None}
        self.store.transition_construction_run(
            run_id, "awaiting_gap_fill", "awaiting_final_approval", state,
            actor="system", event="construction_candidate_ready",
            details={"gap_method": method, "comparison": comparison,
                     "override_requested": override_requested,
                     "suggested_value": suggested_value,
                     "selected_value": method,
                     "override_rationale": override_rationale,
                     "anomaly_method": anomaly_method,
                     "proxy_id": run["state"].get("proxy_series_id") if proxy is not None else None,
                     "llm_suggested_method": (run["state"].get("llm_guidance") or {}).get(
                         "gap_filling", {}).get("recommendation")})
        return comparison

    @staticmethod
    def _comparison_statistics(before: pd.Series, after: pd.Series) -> dict[str, Any]:
        def movement_stats(values: pd.Series) -> dict[str, Any]:
            if len(values.dropna()) < 2:
                return {"level_std": None, "return_std": None, "max_abs_return": None}
            # Do not compress missing timestamps before computing returns: that
            # would manufacture multi-day jumps as if they were daily returns.
            changes = _returns(values)
            return {"level_std": float(values.std()) if len(values.dropna()) > 1 else None,
                    "return_std": float(changes.std()) if len(changes) > 1 else None,
                    "max_abs_return": float(changes.abs().max()) if len(changes) else None}

        observed = before.notna()
        deviation = (after[observed] - before[observed]).abs()
        return {
            "observations": len(before),
            "missing_before": int(before.isna().sum()),
            "missing_after": int(after.isna().sum()),
            "filled": int((before.isna() & after.notna()).sum()),
            "observed_values_changed": int((deviation > 1e-9).sum()),
            "MAE_on_truly_missing_values": None,  # Cannot infer unknown ground truth.
            "before": movement_stats(before),
            "after": movement_stats(after),
        }

    def compare(self, run_id: str) -> pd.DataFrame:
        run = self.get(run_id)
        if "proposed_series_id" not in run["state"]:
            raise ValueError("Generate a construction candidate first")
        before = self.store.select_series(run["state"]["merged_series_id"])
        after = self.store.select_series(run["state"]["proposed_series_id"])
        data = pd.DataFrame({"source_selected": before, "proposed": after})
        data["was_missing"] = data["source_selected"].isna()
        data["difference"] = data["proposed"] - data["source_selected"]
        return data

    def review_final(self, run_id: str, *, approve: bool, actor: str,
                     comment: str = "") -> str | None:
        run = self.get(run_id)
        if run["stage"] != "awaiting_final_approval":
            raise ValueError("A construction candidate must await final review")
        if ("approve" if approve else "reject") not in actions("final_review"):
            raise ValueError("This review action is disabled in construction_actions.yaml")
        state = run["state"].copy()
        if not approve:
            state["stage"] = "awaiting_gap_fill"
            self.store.transition_construction_run(
                run_id, "awaiting_final_approval", "awaiting_gap_fill", state,
                actor=actor, event="construction_rejected",
                details={"comment": comment, "previous_method": state.get("gap_method")})
            return None
        output_id = f"construction/{run_id}/approved"
        proposed = self.store.select_series(state["proposed_series_id"])
        self.store.insert_series(output_id, proposed, replace=True)
        state.update({"stage": "approved", "approved_series_id": output_id})
        self.store.transition_construction_run(
            run_id, "awaiting_final_approval", "approved", state,
            actor=actor, event="construction_approved",
            details={"comment": comment, "output_id": output_id,
                     "metrics": state.get("comparison", {})})
        self.store.record_operation(output_id, "reviewed_construction",
                                    {"run_id": run_id, "actor": actor,
                                     "sources": state["selected_sources"],
                                     "method": state["gap_method"]})
        return output_id

    def context_summary(self, run_id: str) -> str:
        """Only aggregate quality stats, never tick-by-tick arrays or dates/values."""
        run = self.get(run_id)
        parts = [f"Asset {run['asset']}; stage {run['stage']}."]
        for row in run["candidates"]:
            q = row["quality"]
            parts.append(f"{row['source']}: missing_rate={q['missing_rate']:.2%}, "
                         f"anomalies={q['anomalies']}, quality_score={q['quality_score']}.")
        parts.append("The final source selection and repair require explicit human approval.")
        return "\n".join(parts)
