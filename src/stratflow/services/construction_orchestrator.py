"""Thin workflow facade over DB-backed construction and approved quantitative tools.

Modes:
  deterministic: fixed numeric heuristics, no model call
  llm: injected LiteLLM ReAct advisor, read-only summaries, human approved
  rl: loaded *trained* policy for proposed reconstruction; no LLM needed

No execution mode may approve its own source choice or publish a repair.
Each call is safe to repeat after a Streamlit rerun using persisted run IDs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Any, TypedDict
from pathlib import Path
import numpy as np
import pandas as pd

from stratflow.config import GAP_METHODS
from stratflow.services.construction_prompts import (
    ConstructionPlan, ConstructionPrompt, load_construction_prompts,
    render_custom_instruction, ASSET_CLASSES,
)
from stratflow.services.construction_workflow import ConstructionWorkflowService


class GraphState(TypedDict, total=False):
    run_id: str
    stage: str
    mode: str
    asset: str
    pending_gate: str
    available_actions: list[str]


@dataclass(frozen=True)
class WorkflowAdvice:
    mode: str
    stage: str
    recommendation: str
    explanation: str
    ordered_candidates: tuple[str, ...] = ()
    model: str = ""
    next_stage: str = ""
    human_action: str = ""


class BaseConstructionAdvisor:
    name: str

    def advise(self, service: ConstructionWorkflowService, run: dict, stage: str) -> WorkflowAdvice:
        raise NotImplementedError


class DeterministicAdvisor(BaseConstructionAdvisor):
    name = "deterministic"

    @staticmethod
    def _rank(run: dict) -> tuple[str, ...]:
        objective = run["state"].get("plan", {}).get("selection_goal", "quality")
        def key(candidate):
            q = candidate["quality"]
            if objective == "fewest_gaps":
                return (q["missing_rate"], -q["quality_score"], candidate["source"])
            if objective == "stability":
                return (q["flat_return_rate"], q.get("anomaly_rate") or 0.0,
                        -q["quality_score"], candidate["source"])
            return (-q["quality_score"], q["missing_rate"], candidate["source"])
        return tuple(x["source"] for x in sorted(run["candidates"], key=key))

    def advise(self, service: ConstructionWorkflowService, run: dict, stage: str) -> WorkflowAdvice:
        if stage == "source_selection":
            ordered = self._rank(run)
            limit = run["state"].get("plan", {}).get("source_count", 1)
            return WorkflowAdvice(self.name, stage, ordered[0],
                "Ranked numerical vendor quality using the configured objective. "
                "Human confirmation and source priority are required.", ordered[:limit])
        preferred = run["state"].get("plan", {}).get("gap_method", "forward_fill")
        return WorkflowAdvice(self.name, stage, preferred,
            "Configured gap method, advisory only; check causal constraints and approve proposal.")


class LLMAdvisor(BaseConstructionAdvisor):
    name = "llm"

    def advise(self, service: ConstructionWorkflowService, run: dict, stage: str) -> WorkflowAdvice:
        result = service.llm_guidance(run["run_id"], stage=stage,
                                      instruction=run["state"].get("instruction", ""))
        return WorkflowAdvice(self.name, stage, result.recommendation,
                              result.rationale, (result.recommendation,), result.model,
                              result.next_stage, result.human_action)


class RLAdvisor(BaseConstructionAdvisor):
    name = "rl"

    def advise(self, service: ConstructionWorkflowService, run: dict, stage: str) -> WorkflowAdvice:
        if stage == "source_selection":
            baseline = DeterministicAdvisor().advise(service, run, stage)
            return WorkflowAdvice(self.name, stage, baseline.recommendation,
                "Vendor screening uses deterministic data-quality ranking. The saved RL policy "
                "applies only to the later gap-reconstruction stage.", baseline.ordered_candidates)
        if not service.config.construction.rl_enabled:
            raise ValueError("RL construction disabled by profile")
        policy_path = Path(service.config.rl.policy_path).expanduser()
        if not policy_path.is_file():
            raise FileNotFoundError(f"No trained RL policy found at {policy_path}")
        from stratflow.rl import LinUCBPolicy, FeatureBuilder
        from stratflow.rl.simulation import GapEpisode
        policy = LinUCBPolicy.load(policy_path)
        baseline = service.store.select_series(run["state"]["merged_series_id"])
        missing = baseline.isna().to_numpy()
        starts = np.flatnonzero(missing & ~np.r_[False, missing[:-1]])
        if len(starts) == 0:
            return WorkflowAdvice(self.name, stage, "forward_fill",
                                  "No gaps remain after vendor priority merge.")
        builder = FeatureBuilder(service.config, anomaly_method=service.config.rl.anomaly_method)
        picked = []
        for start in starts:
            end = int(start)
            while end < len(baseline) and missing[end]:
                end += 1
            if start < 30:
                continue
            prefix = baseline.iloc[:end].copy()
            episode = GapEpisode(prefix, prefix.iloc[start:end].copy(), int(start), end, "inference")
            feat = builder.from_episode(episode)
            if policy.n_features != feat.shape[0]:
                raise ValueError("Trained RL feature schema does not match current construction")
            picked.append(policy.choose(feat, explore=0))
        if not picked:
            return WorkflowAdvice(self.name, stage, "forward_fill",
                                  "Insufficient causal pre-gap history; manual review required.")
        if set(picked) - set(GAP_METHODS):
            # The RL construction service may have additional trained actions;
            # it must execute the saved policy itself, not an invented method.
            recommendation = "rl"
        elif len(set(picked)) > 1:
            recommendation = "rl"  # per-gap method selection, rather than one global method
        else:
            recommendation = picked[0]
        return WorkflowAdvice(self.name, stage, recommendation,
            f"Loaded trained policy {policy_path.name}; proposed actions per eligible "
            f"gap: {', '.join(picked[:12])}. Human confirmation required.", model="LinUCB")


class ConstructionAdvisorFactory:
    _implementations = {
        "deterministic": DeterministicAdvisor,
        "llm": LLMAdvisor,
        "rl": RLAdvisor,
    }

    @classmethod
    def create(cls, mode: str) -> BaseConstructionAdvisor:
        if mode not in cls._implementations:
            raise ValueError(f"Unknown construction workflow mode {mode}")
        return cls._implementations[mode]()


class ConstructionOrchestrator:
    """Shared UI/CLI/notebook entry point; stores only compact decision metadata."""

    def __init__(self, context, *, service: ConstructionWorkflowService | None = None):
        from stratflow.clients.context import LLMContext

        self.context = LLMContext.from_value(context)
        config = self.context.config
        self.config = config
        self.service = service or ConstructionWorkflowService(config)
        self._owns_service = service is None

    def close(self):
        if self._owns_service:
            self.service.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    @staticmethod
    def prompt_library() -> dict[str, ConstructionPrompt]:
        return load_construction_prompts()

    def start(self, asset: str, sources: Mapping[str, pd.Series], *,
              asset_class: str = "EQUITY", mode: str = "deterministic",
              agent_id: str = "anomaly_detection", prompt_id: str = "",
              prompt_values: Mapping[str, Any] | None = None,
              custom_instruction: str = "", plan: ConstructionPlan | None = None,
              anomaly_method: str | None = None, description: str = "") -> str:
        if asset_class not in ASSET_CLASSES:
            raise ValueError(f"Unknown asset class {asset_class}")
        from stratflow.llm_agents.catalogue import AgentCatalogue
        catalogue = AgentCatalogue()
        permitted_agents = {"time_series_react", "anomaly_detection", "data_quality_governance", "gap_filling",
                            "rl_time_series_construction", "rl_gap_filling", "proxy_analysis"}
        if agent_id not in catalogue.agents or agent_id not in permitted_agents:
            raise ValueError("Construction agent must be a registered, permitted specialist")
        template = self.prompt_library().get(prompt_id) if prompt_id else None
        if prompt_id and not template:
            raise ValueError(f"Unknown construction playbook {prompt_id}")
        if template and agent_id != template.agent_id:
            # Keep older callers that do not name an agent working, but use
            # the template's registered specialist rather than mismatching it.
            if agent_id == "anomaly_detection":
                agent_id = template.agent_id
            else:
                raise ValueError("Selected template does not belong to the selected agent")
        if template and asset_class not in template.asset_classes:
            raise ValueError(f"Playbook {prompt_id} not applicable to {asset_class}")
        instruction = (template.render(prompt_values or {}) if template
                       else render_custom_instruction(custom_instruction[:3000], prompt_values or {}))
        selected_plan = plan or (template.plan if template else ConstructionPlan())
        detector = anomaly_method or selected_plan.anomaly_method
        # Interpret date variables as numeric *data window* selection, not an
        # LLM-side instruction. Reject empty windows before anything is stored.
        values = prompt_values or {}
        lower, upper = values.get("start_date"), values.get("end_date")
        filtered = {}
        for source, series in sources.items():
            data = series
            if lower:
                data = data.loc[pd.to_datetime(data.index).date >= pd.Timestamp(lower).date()]
            if upper:
                data = data.loc[pd.to_datetime(data.index).date <= pd.Timestamp(upper).date()]
            if data.empty:
                raise ValueError(f"No observations for {source} in selected date range")
            filtered[source] = data
        from stratflow.services.construction_graph import ConstructionGraphEngine
        return ConstructionGraphEngine(self.service).screen_sources(asset, filtered, anomaly_method=detector,
                 mode=mode, asset_class=asset_class, agent_id=agent_id,
                 prompt_id=prompt_id, rendered_instruction=instruction, plan=selected_plan,
                 description=description.strip())

    def advise(self, run_id: str, stage: str, *, listener=None) -> WorkflowAdvice:
        """Always use LangGraph for deterministic, RL and LLM recommendations."""
        if stage not in {"source_selection", "gap_filling"}:
            raise ValueError(f"Unsupported construction advice stage: {stage}")
        from stratflow.services.construction_graph import ConstructionGraphEngine
        request = "advise_source" if stage == "source_selection" else "advise_gap"
        from stratflow.clients.context import LLMContext
        from stratflow.monitoring.llm_trace import capture_trace
        self.service.get(run_id)
        from contextlib import nullcontext
        active = LLMContext.current()
        scope = nullcontext(active) if active else LLMContext(self.service.config)
        with scope as ctx:
            try:
                with capture_trace(f"construction_{stage}", listener=listener) as trace:
                    trace.record("construction_stage_started", stage=stage, status="entered")
                    result = ConstructionGraphEngine(self.service).invoke(run_id, request)["result"]
                    trace.record("construction_stage_completed", stage=stage,
                                 status="success", action=str(result.get("recommendation", "")))
            finally:
                self.last_trace = trace
                self.service.store.save_stage_trace(run_id, stage, ctx.session_id, trace)

        return WorkflowAdvice(result["mode"], stage, result["recommendation"],
                              result["explanation"], tuple(result["ordered_candidates"]),
                              result.get("model", ""), result.get("next_stage", ""),
                              result.get("human_action", ""))

    def attach_proxy(self, run_id: str, proxy: pd.Series, *, name: str,
                     actor: str = "analyst") -> str:
        """Graph-routed proxy attachment; series remain outside graph checkpoints."""
        from stratflow.services.construction_graph import ConstructionGraphEngine
        return ConstructionGraphEngine(self.service).attach_proxy(run_id, proxy,
                                                                   name=name, actor=actor)

    def approve_sources(self, run_id: str, sources: list[str], *, actor: str,
                        comment: str = "", override_requested: bool = False,
                        suggested_value: str = "", selected_value: str = "",
                        override_rationale: str = "") -> None:
        """LangGraph review gate: persist a named human source-priority decision."""
        from stratflow.services.construction_graph import ConstructionGraphEngine
        ConstructionGraphEngine(self.service).invoke(run_id, "approve_sources",
               selected_sources=list(sources), actor=actor, comment=comment,
               override_requested=override_requested, suggested_value=suggested_value,
               selected_value=selected_value or ",".join(sources),
               override_rationale=override_rationale)

    def build_candidate(self, run_id: str, *, method: str, anomaly_method: str | None = None,
                        allow_lookahead: bool = False, override_requested: bool = False,
                        suggested_value: str = "", override_rationale: str = "") -> dict:
        """Graph numeric action: produce an unapproved, persisted repair."""
        from stratflow.services.construction_graph import ConstructionGraphEngine
        return ConstructionGraphEngine(self.service).invoke(run_id, "build_candidate",
             method=method, anomaly_method=anomaly_method,
             allow_lookahead=allow_lookahead, override_requested=override_requested,
             suggested_value=suggested_value, selected_value=method,
             override_rationale=override_rationale)["result"]

    def review_final(self, run_id: str, *, approve: bool, actor: str,
                     comment: str = "") -> str | None:
        """LangGraph human gate: approve or reject a proposed repair."""
        from stratflow.services.construction_graph import ConstructionGraphEngine
        return ConstructionGraphEngine(self.service).invoke(
            run_id, "review_final", approve=approve,
            actor=actor, comment=comment,
        )["result"]
