"""LangGraph execution engine for all Time-Series Construction modes.

Every action (including deterministic ranking and explicit human decisions)
passes through a graph node. Only compact IDs, source names, methods and
quality recommendations travel in graph state; prices live exclusively in the
DBStore and are read by trusted service methods. LangGraph is REQUIRED: there
is no silent sequential fallback for deterministic workflows.
"""
from __future__ import annotations

from typing import Any, Mapping, TypedDict
import pandas as pd

from stratflow.services.construction_workflow import ConstructionWorkflowService


class ConstructionGraphState(TypedDict, total=False):
    run_id: str
    asset: str
    source_count: int
    stage: str
    mode: str
    request: str
    actor: str
    comment: str
    selected_sources: list[str]
    method: str
    allow_lookahead: bool
    anomaly_method: str | None
    approve: bool
    recommendation: str
    explanation: str
    ordered_candidates: list[str]
    model: str
    result: dict[str, Any] | str | None
    pending_gate: str
    available_actions: list[str]
    next_stage: str
    human_action: str
    override_requested: bool
    suggested_value: str
    selected_value: str
    override_rationale: str


class ConstructionGraphEngine:
    """Graph-first service adapter, never owned by a Streamlit widget.

    Production requires ``langgraph``. When a gate is awaiting approval,
    graph invocation stops; a separate named human action invokes a new graph
    from the persisted SQLite stage and resumes via its approved service call.
    """

    def screen_sources(self, asset: str, sources: Mapping[str, pd.Series], **settings: Any) -> str:
        """LangGraph entry node for CSV screening / new-run persistence.

        The source data remains in the trusted service closure; graph state
        contains only asset identifier, source count and newly assigned run ID.
        This also means a LangGraph checkpoint cannot serialise market ticks.
        """
        from langgraph.graph import StateGraph, START, END

        def screen(state: ConstructionGraphState) -> dict:
            run_id = self.service.create_run(asset, sources, **settings)
            return {"run_id": run_id, "stage": "awaiting_source_selection",
                    "mode": settings.get("mode", "deterministic")}

        graph = StateGraph(ConstructionGraphState)
        graph.add_node("screen_sources_and_store_quality", screen)
        graph.add_edge(START, "screen_sources_and_store_quality")
        graph.add_edge("screen_sources_and_store_quality", END)
        result = graph.compile().invoke({"asset": asset, "source_count": len(sources)},
                                        config={"recursion_limit": 12})
        return result["run_id"]

    def attach_proxy(self, run_id: str, proxy: pd.Series, *, name: str,
                     actor: str = "analyst") -> str:
        """Persist a reviewer-selected proxy through a graph node, not graph state."""
        from langgraph.graph import StateGraph, START, END

        def save(state: ConstructionGraphState) -> dict:
            run = self.service.get(state["run_id"])
            if run["stage"] not in {"awaiting_source_selection", "awaiting_gap_fill"}:
                raise ValueError("A proxy cannot be attached after creating a repair")
            return {"result": self.service.attach_proxy(run_id, proxy, name=name, actor=actor)}

        graph = StateGraph(ConstructionGraphState)
        graph.add_node("persist_reviewer_proxy", save)
        graph.add_edge(START, "persist_reviewer_proxy")
        graph.add_edge("persist_reviewer_proxy", END)
        return graph.compile().invoke({"run_id": run_id}, config={"recursion_limit": 12})["result"]

    VALID_REQUESTS = {"advise_source", "advise_gap", "approve_sources",
                      "build_candidate", "review_final"}

    def __init__(self, service: ConstructionWorkflowService):
        self.service = service

    def build(self):
        from langgraph.graph import StateGraph, START, END

        graph = StateGraph(ConstructionGraphState)

        def load(state: ConstructionGraphState) -> dict:
            run = self.service.get(state["run_id"])
            stage, mode, request = run["stage"], run["state"].get("workflow_mode", "deterministic"), state["request"]
            requirements = {
                "advise_source": "awaiting_source_selection",
                "approve_sources": "awaiting_source_selection",
                "advise_gap": "awaiting_gap_fill",
                "build_candidate": "awaiting_gap_fill",
                "review_final": "awaiting_final_approval",
            }
            if request not in self.VALID_REQUESTS:
                raise ValueError(f"Unknown construction graph action: {request}")
            if stage != requirements[request]:
                raise ValueError(f"Action {request} requires stage {requirements[request]}; got {stage}")
            if mode not in {"deterministic", "llm", "rl"}:
                raise ValueError(f"Invalid persisted construction execution mode: {mode}")
            return {"stage": stage, "mode": mode}

        def route(state: ConstructionGraphState) -> str:
            request = state["request"]
            if request in {"advise_source", "advise_gap"}:
                step = "source" if request == "advise_source" else "gap"
                return f"{state['mode']}_{step}"
            return request

        def advise(state: ConstructionGraphState, mode: str, stage: str) -> dict:
            # Load full candidates only in the trusted service node; NEVER put
            # their series or numerical vectors in LangGraph state.
            from stratflow.services.construction_orchestrator import ConstructionAdvisorFactory
            run = self.service.get(state["run_id"])
            rec = ConstructionAdvisorFactory.create(mode).advise(self.service, run, stage)
            return {"recommendation": rec.recommendation,
                    "explanation": rec.explanation,
                    "ordered_candidates": list(rec.ordered_candidates),
                    "model": rec.model,
                    "next_stage": rec.next_stage,
                    "human_action": rec.human_action,
                    "pending_gate": "source_approval" if stage == "source_selection" else "gap_proposal",
                    "available_actions": ["approve_sources", "inspect_quality"] if stage == "source_selection"
                    else ["build_candidate", "attach_proxy"]}

        def record(state: ConstructionGraphState) -> dict:
            # LLMAdvisor persists evidence and recommendation through its own
            # trusted stage service; deterministic and RL do so once here.
            if state["mode"] != "llm":
                run = self.service.get(state["run_id"])
                stage = "source_selection" if state["request"] == "advise_source" else "gap_filling"
                self.service.store.record_construction_reasoning(
                    state["run_id"], stage, mode=state["mode"],
                    agent=run["state"].get("stage_agents", {}).get(stage, state["mode"]),
                    model=state.get("model", ""), recommendation=state["recommendation"],
                    explanation=state["explanation"],
                    evidence={"suggested_sources": state.get("ordered_candidates", []),
                              "execution_engine": "langgraph", "read_only": True})
                fresh = dict(run["state"])
                guidance = dict(fresh.get("workflow_guidance") or {})
                guidance[stage] = {
                    "mode": state["mode"], "recommendation": state["recommendation"],
                    "ordered_candidates": state.get("ordered_candidates", []),
                    "explanation": state["explanation"], "engine": "langgraph"}
                fresh["workflow_guidance"] = guidance
                self.service.store.transition_construction_run(
                    state["run_id"], run["stage"], run["stage"], fresh,
                    actor=f"graph:{state['mode']}", event=f"{state['mode']}_{stage}_advice",
                    details={"recommendation": state["recommendation"],
                             "execution_engine": "langgraph", "human_approval_required": True})
            return {"result": {"recommendation": state["recommendation"],
                                "explanation": state["explanation"],
                                "ordered_candidates": state.get("ordered_candidates", []),
                                "model": state.get("model", ""), "mode": state["mode"],
                                "next_stage": state.get("next_stage", ""),
                                "human_action": state.get("human_action", "")}}

        def approve_sources(state: ConstructionGraphState) -> dict:
            if not str(state.get("actor", "")).strip():
                raise ValueError("A named human reviewer is required for source approval")
            self.service.approve_sources(state["run_id"], state.get("selected_sources", []),
                                         actor=state["actor"], comment=state.get("comment", ""),
                                         override_requested=state.get("override_requested", False),
                                         suggested_value=state.get("suggested_value", ""),
                                         selected_value=",".join(state.get("selected_sources", [])),
                                         override_rationale=state.get("override_rationale", ""))
            return {"result": {"status": "awaiting_gap_fill"}, "pending_gate": "gap_proposal"}

        def build_candidate(state: ConstructionGraphState) -> dict:
            metrics = self.service.build_candidate(state["run_id"],
                 method=state.get("method", "forward_fill"),
                 anomaly_method=state.get("anomaly_method"),
                 allow_lookahead=state.get("allow_lookahead", False),
                 override_requested=state.get("override_requested", False),
                 suggested_value=state.get("suggested_value", ""),
                 override_rationale=state.get("override_rationale", ""))
            return {"result": metrics, "pending_gate": "final_approval"}

        def review_final(state: ConstructionGraphState) -> dict:
            if not str(state.get("actor", "")).strip():
                raise ValueError("A named human reviewer is required for final approval")
            output = self.service.review_final(state["run_id"],
                      approve=state.get("approve", False), actor=state["actor"],
                      comment=state.get("comment", ""))
            return {"result": output,
                    "pending_gate": "none" if output else "gap_proposal"}

        graph.add_node("load_persisted_checkpoint", load)
        graph.add_edge(START, "load_persisted_checkpoint")
        choices = {}
        for mode in ("deterministic", "llm", "rl"):
            for step, stage in (("source", "source_selection"), ("gap", "gap_filling")):
                name = f"{mode}_{step}"
                choices[name] = name
                graph.add_node(name, lambda state, mode=mode, stage=stage: advise(state, mode, stage))
                graph.add_edge(name, "persist_recommendation")
        graph.add_node("persist_recommendation", record)
        graph.add_edge("persist_recommendation", END)
        actions = {"approve_sources": approve_sources, "build_candidate": build_candidate,
                   "review_final": review_final}
        for name, callback in actions.items():
            graph.add_node(name, callback)
            choices[name] = name
            graph.add_edge(name, END)
        graph.add_conditional_edges("load_persisted_checkpoint", route, choices)
        return graph.compile()

    def invoke(self, run_id: str, request: str, **parameters: Any) -> ConstructionGraphState:
        # Explicit allowlist of compact graph inputs, preventing secrets and
        # time series from accidentally entering LangGraph checkpoints.
        fields = {"actor", "comment", "selected_sources", "method", "allow_lookahead",
                  "anomaly_method", "approve", "override_requested", "suggested_value",
                  "selected_value", "override_rationale"}
        unknown = set(parameters) - fields
        if unknown:
            raise ValueError(f"Unsupported graph inputs: {sorted(unknown)}")
        return self.build().invoke({"run_id": run_id, "request": request, **parameters},
                                  config={"recursion_limit": 16})
