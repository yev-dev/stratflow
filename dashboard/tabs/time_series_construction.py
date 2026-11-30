"""Presentation-only guided Time-Series Construction workspace.

All decisions, QA and numeric series operations are delegated to
ConstructionOrchestrator/ConstructionWorkflowService and DBStore.
"""
from __future__ import annotations
from dataclasses import replace
import plotly.express as px
from plotly.subplots import make_subplots
from stratflow.utils.analyst import current_analyst
from stratflow.services.stage_plans import actions, confirm, propose, GAP
from stratflow.monitoring.llm_trace import capture_trace
from stratflow.services.construction_prompts import stage_agents
import pandas as pd
import streamlit as st

from components.construction_prompts import render_construction_prompt
from components.construction_monitor import render_construction_monitor
from components.llm_trace_panel import remember_trace
from stratflow.config import AppConfig
from stratflow.llm_agents.catalogue import AgentCatalogue
from components.agent_definition import (
    render_selected_agent_definition,
    selected_agent_id,
)
from stratflow.reporting.construction_quality import export_construction_excel
from stratflow.services.construction_orchestrator import ConstructionOrchestrator
from stratflow.services.construction_prompts import ASSET_CLASSES
from stratflow.services.construction_workflow import ConstructionWorkflowService
from stratflow.services.multi_series import read_time_series_files
from stratflow.services.llm_responses import normalize_response

STEPS = ["Upload sources", "Anomaly & quality", "Source approval", "Gap filling", "Final approval"]
STAGE_PROGRESS = {"awaiting_source_selection": 2, "awaiting_gap_fill": 3,
                  "awaiting_final_approval": 4, "approved": 5}


def _stepper(stage: str) -> None:
    position = STAGE_PROGRESS.get(stage, 0)
    st.progress(position / len(STEPS), text=f"Stage {position} of {len(STEPS)}")
    cols = st.columns(len(STEPS))
    for i, (col, name) in enumerate(zip(cols, STEPS), start=1):
        col.caption(("● " if i <= position else "○ ") + name)


def _quality_frame(run: dict) -> pd.DataFrame:
    return pd.DataFrame([{"source": c["source"], **c["quality"]} for c in run["candidates"]])


def _quality_charts(service: ConstructionWorkflowService, run: dict, scope="active") -> None:
    quality = _quality_frame(run)
    st.dataframe(quality.sort_values("quality_score", ascending=False),
                 height=230, width="stretch", hide_index=True)
    if not quality.empty:
        left, right = st.columns(2)
        left.plotly_chart(px.bar(quality, x="source", y="quality_score", height=250),
                          key=f"{scope}_quality")
        right.plotly_chart(px.bar(quality, x="source", y=["missing_rate", "flat_return_rate"],
                                  barmode="group", height=250), key=f"{scope}_rates")
    series = {item["source"]: service.store.select_series(item["series_id"])
              for item in run["candidates"]}
    if series:
        st.plotly_chart(px.line(pd.concat(series, axis=1), height=270), key=f"{scope}_sources")
    with st.expander("Per-source anomaly score history", expanded=False):
        scores = {item["source"]: service.store.select_series(item["score_series_id"])
                  for item in run["candidates"] if item.get("score_series_id")}
        if scores:
            st.plotly_chart(px.line(pd.concat(scores, axis=1), height=230), key=f"{scope}_scores")
        else:
            st.caption("No calibrated scores returned (insufficient history or detector failure).")


def _recommend(orchestrator: ConstructionOrchestrator, run_id: str, stage: str) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from queue import Queue, Empty

    updates = Queue()
    context = orchestrator.context.child()

    def work():
        with context, ConstructionOrchestrator(context) as worker:
            try:
                result = worker.advise(run_id, stage, listener=updates.put)
                return result, worker.last_trace, None
            except Exception as exc:
                return None, getattr(worker, "last_trace", None), exc

    with st.status("Running workflow recommendation", expanded=True) as status:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(work)
            while not future.done() or not updates.empty():
                try:
                    row = updates.get(timeout=0.15)
                except Empty:
                    continue
                status.write(" · ".join(str(row[k]) for k in
                             ("event", "action", "tool", "model", "output_tokens") if k in row))
            response, trace, error = future.result()
        if trace is not None:
            remember_trace(trace)
        if error:
            status.update(label=f"Recommendation failed ({type(error).__name__})", state="error")
            st.caption("Inspect the recorded workflow trace and the active connection settings.")
            return
        status.update(label="Recommendation ready", state="complete")
        st.write(response.explanation)
        if response.next_stage:
            st.info(f"Next stage: {response.next_stage.replace('_', ' ')}", icon=":material/route:")
        if response.human_action:
            st.warning(f"Human action required: {response.human_action}", icon=":material/person_check:")
    st.rerun()


def _new_run(cfg: AppConfig, orchestrator: ConstructionOrchestrator) -> None:
    st.subheader("1 · Select execution mode and upload market data")
    mode = st.radio("Workflow execution", ["deterministic", "llm", "rl"],
                    index=["deterministic", "llm", "rl"].index(cfg.construction.workflow_mode),
                    horizontal=True, key="sf_workflow_mode",
                    help="All modes use the same database and both human approval gates.")
    if mode == "llm":
        st.info(f"Selected LiteLLM: {cfg.llm.provider} / {cfg.llm.model}. "
                "Only aggregated quality evidence is passed to the model.")
    if mode == "rl" and not cfg.construction.rl_enabled:
        st.warning("RL is disabled in the configuration profile. Enable construction.rl_enabled "
                   "and supply a trained policy before selecting RL.")
    a, b = st.columns(2)
    asset_class = a.selectbox("Asset class", ASSET_CLASSES, key="sf_asset_class")
    asset = b.text_input("Asset identifier", value=asset_class, key="sf_asset_id")
    description = st.text_area(
        "Workflow description (optional)",
        max_chars=500,
        placeholder="Why is this workflow being created or what should be reviewed?",
        height="content",
        key="sf_workflow_description",
    )
    agent = "anomaly_detection"
    default_instruction = ""
    if mode in {"llm", "rl"}:
        catalogue = AgentCatalogue()
        registered = ["time_series_react", "anomaly_detection", "data_quality_governance", "gap_filling",
                      "rl_time_series_construction", "rl_gap_filling", "proxy_analysis"]
        agent = selected_agent_id("time_series_react" if mode == "llm" else "anomaly_detection",
                                  allowed_ids=tuple(registered))
        st.caption(f"Selected specialist agent: {catalogue.agents[agent].name}")
        workflow = catalogue.workflows["construction_llm_agentic" if mode == "llm" else "construction_rl_policy"]
        st.write(workflow.goal)
        st.caption(workflow.instructions)
        roles = stage_agents(mode, agent)
        st.table([{"Stage": stage.replace("_", " ").title(),
                   "Responsible": "Analyst" if role == "analyst" else catalogue.agents[role].name}
                  for stage, role in roles.items()])
        default_instruction = catalogue.agents[agent].goal + " Apply this review to {{ asset }}."
    uploaded = st.file_uploader("Source candidate CSV(s)", type=["csv"],
                                accept_multiple_files=True, key="sf_new_sources")
    collection = None
    if uploaded:
        try:
            collection = read_time_series_files([(f.name, f.getvalue()) for f in uploaded],
                                                join=cfg.construction.multi_series_join)
        except (ValueError, KeyError, TypeError) as exc:
            st.error(f"CSV parsing failed: {exc}")
    if mode in {"llm", "rl"}:
        render_selected_agent_definition(
            agent,
            catalogue,
            expanded=False,
            key_prefix=f"construction_{mode}",
        )
    with st.expander("LLM Instructions & Template" if mode == "llm" else "Workflow instructions & template",
                     expanded=True):
        prompt_form = render_construction_prompt(
            asset_class, asset, agent_id=None if mode == "deterministic" else agent,
            min_date=collection.frame.index.min().date() if collection else None,
            max_date=collection.frame.index.max().date() if collection else None,
            default_instruction=default_instruction, key=f"sf_prompt_{mode}_{agent}_{asset_class}")
    if collection is None:
        st.info("Upload candidate CSVs to start quality screening.")
        return
    sources = st.multiselect("Sources included in quality screening", list(collection.frame.columns),
                             default=list(collection.frame.columns), key="sf_sources")
    st.dataframe(collection.frame.head(15), height=185, width="stretch")
    st.plotly_chart(px.line(collection.frame, height=240), key="sf_upload_chart")
    a, b = st.columns(2)
    allowed_detectors = [d for d in actions("screening") if d != "rag" or cfg.construction.rag_anomaly_enabled]
    if not allowed_detectors:
        st.warning("Enable a screening method in the action library.")
        return
    detector = a.selectbox("Anomaly detector", allowed_detectors,
                           index=allowed_detectors.index(prompt_form.plan.anomaly_method)
                           if prompt_form.plan.anomaly_method in allowed_detectors else 0,
                           key="sf_screening_detector")
    b.caption("Your prompt's configured policy selects a goal and suggested source count. "
              "The analyst still confirms actual source priority.")
    if st.button("Screen all selected vendors", type="primary", disabled=not sources or
                 bool(prompt_form.error) or (mode == "llm" and not cfg.llm.enabled) or (mode == "rl" and not cfg.construction.rl_enabled),
                 key="sf_create_run"):
        try:
            run_id = orchestrator.start(asset, {s: collection.frame[s] for s in sources},
                asset_class=asset_class, mode=mode, agent_id=agent,
                prompt_id="" if prompt_form.key == "custom" else prompt_form.key,
                prompt_values=prompt_form.values, custom_instruction=prompt_form.prompt,
                plan=prompt_form.plan, anomaly_method=detector, description=description)
            st.session_state["sf_pending_construction"] = run_id
            st.rerun()
        except Exception as exc:
            st.error(f"Unable to start construction: {exc}")


def _stage_input(service, run, *, detector=None):
    if run["state"].get("workflow_mode") != "llm":
        return False
    rid, stage = run["run_id"], run["stage"]
    prefix = f"stage_{rid}_{stage}"
    mode = st.radio("Gate instructions", ["Standard actions", "Custom instruction"],
                    horizontal=True, key=prefix + "_mode")
    if mode == "Standard actions":
        return False
    instruction = st.text_area("What should this stage do?", key=prefix + "_text", height="content")
    future = stage == GAP and st.checkbox("Permit retrospective interpolation for this plan",
                                           key=prefix + "_future")
    if st.button("Apply LLM instructions", disabled=not instruction.strip(), key=prefix + "_apply"):
        with capture_trace("construction_stage_instruction") as trace:
            try:
                propose(service, rid, instruction, allow_lookahead=future)
            except (ValueError, RuntimeError, TimeoutError) as exc:
                st.error(str(exc))
                return True
        remember_trace(trace)
        service.store.save_stage_trace(rid, stage, st.session_state["workflow_session_id"], trace)
        st.rerun()
    request = run["state"].get("stage_request", {})
    if request.get("stage") == stage:
        st.write(request["instruction"])
        if request.get("raw_response") or request.get("llm_response"):
            with st.expander("Agent reasoning and decision response", expanded=True):
                st.caption("Raw preserves the exact LiteLLM text. Normalized shows the parsed, validated meaning.")
                if request.get("provider_summary"):
                    st.caption("Provider-visible summary")
                    st.write(request["provider_summary"])
                raw, normalized = st.tabs(["Raw", "Normalized"])
                with raw:
                    st.code(request.get("raw_response", request.get("llm_response", "")),
                            language="json", wrap_lines=True)
                with normalized:
                    value = request.get("normalized_response")
                    if value is None:
                        value = normalize_response(request.get("raw_response") or request.get("llm_response") or "")[
                            "normalized_response"]
                    if value is not None:
                        st.json(value, expanded=True)
                    else:
                        st.warning("The raw response could not be normalized into valid JSON.")
        if request.get("question"):
            st.warning(request["question"])
        if request.get("review"):
            st.write(request["review"])
        if request.get("status") == "ready":
            st.json(request["plan"])
            for row in request["evidence"]:
                st.write(row)
            if st.button("Confirm dated plan", key=prefix + "_confirm",
                         disabled=instruction != request["instruction"] or future != request["allow_lookahead"]):
                try:
                    confirm(service, rid, request["id"], anomaly_method=detector)
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
    return True


def _source_stage(cfg, orchestrator, run):
    st.subheader("2–3 · Inspect anomaly findings and approve vendor priority")
    _quality_charts(orchestrator.service, run)
    st.download_button("Download vendor-quality report (Excel)",
        export_construction_excel(orchestrator.service, run["run_id"]),
        file_name=f"quality_{run['run_id'][:8]}.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    if _stage_input(orchestrator.service, run):
        return
    if st.button("Ask workflow agent to recommend sources", key="sf_quality_advice"):
        _recommend(orchestrator, run["run_id"], "source_selection")
    state = run["state"]
    advice = state.get("workflow_guidance", {}).get("source_selection") or state.get("llm_guidance", {}).get("source_selection", {})
    if advice:
        st.info(f"Agent suggestion: {advice['recommendation']} · "
                f"{advice.get('explanation', advice.get('rationale', ''))}")
    options = [c["source"] for c in run["candidates"]]
    ranked = sorted(run["candidates"], key=lambda r: -r["quality"]["quality_score"])
    selected_default = advice.get("ordered_candidates", []) if advice else []
    if not selected_default:
        selected_default = [c["source"] for c in ranked[:state.get("plan", {}).get("source_count", 1)]]
    allow_source_override = st.checkbox(
        "Allow analyst override",
        value=False,
        key=f"sf_source_override_{run['run_id']}",
        help="Unlock source selection and choose a source priority different from the agent suggestion.",
    )
    source_action = st.selectbox("Source selection action", actions("source_selection"),
                                 key=f"source_action_{run['run_id']}",
                                 index=0,
                                 disabled=not allow_source_override)
    if source_action == "best_quality":
        selected_default = [ranked[0]["source"]]
        st.write("Highest screened quality score", selected_default[0])
    priority = selected_default if source_action == "best_quality" else st.multiselect("Select one or several sources (left-to-right fallback priority)",
                               options, default=[x for x in selected_default if x in options],
                               disabled=not allow_source_override)
    st.caption("No vendor prices are averaged. At every timestamp, the first non-null "
               "approved source is used; per-tick provenance is persisted.")
    reviewer = st.text_input("Reviewer ID", value=current_analyst(), key="sf_qa_reviewer")
    justification = st.text_area("Source selection rationale", key="sf_qa_justification")
    if allow_source_override:
        st.success("Analyst override enabled. The suggestion remains visible, but your selection will govern.")
        if not justification.strip():
            st.caption("Add an override rationale before approval.")
    if st.button("Approve source priority · Gate 1", type="primary", key="sf_approve_source",
                 disabled=not priority or (allow_source_override and not justification.strip())):
        try:
            suggested = advice.get("recommendation", "") if advice else ""
            orchestrator.approve_sources(run["run_id"], priority, actor=reviewer, comment=justification,
                override_requested=allow_source_override, suggested_value=suggested,
                selected_value=",".join(priority), override_rationale=justification)
            st.rerun()
        except (ValueError, RuntimeError) as exc:
            st.error(str(exc))


def _proxy_input(orchestrator, run):
    st.markdown("**Optional proxy dataset**")
    st.caption("Attach a separately prepared proxy. Use direct replacement only for "
               "same-instrument/same-unit quotes; scaled proxy uses causal relative movements.")
    existing = {c["source"]: c["series_id"] for c in run["candidates"]}
    option = st.selectbox("Proxy origin", ["None", "From indexed vendor", "Upload CSV"], key="sf_proxy_origin")
    if option == "From indexed vendor":
        choice = st.selectbox("Vendor proxy", list(existing), key="sf_vendor_as_proxy")
        if st.button("Attach selected vendor as proxy"):
            try:
                data = orchestrator.service.store.select_series(existing[choice])
                orchestrator.attach_proxy(run["run_id"], data, name=choice)
                st.rerun()
            except (ValueError, TypeError) as exc:
                st.error(str(exc))
    if option == "Upload CSV":
        file = st.file_uploader("Proxy date/value CSV", type=["csv"], key="sf_proxy_csv")
        if file and st.button("Save proxy to SQLite"):
            try:
                frame = read_time_series_files([(file.name, file.getvalue())]).frame
                if frame.shape[1] != 1:
                    raise ValueError("Provide one proxy series per file")
                orchestrator.attach_proxy(run["run_id"], frame.iloc[:, 0], name=file.name)
                st.rerun()
            except (ValueError, TypeError) as exc:
                st.error(str(exc))
    if run["state"].get("proxy_series_id"):
        st.success(f"Stored proxy: {run['state']['proxy_name']} · {run['state']['proxy_series_id']}")


def _gap_stage(cfg, orchestrator, run):
    st.subheader("4 · Select and execute gap-filling methodology")
    series = orchestrator.service.store.select_series(run["state"]["merged_series_id"])
    st.caption("Approved source priority: " + " → ".join(run["state"].get("selected_sources", [])))
    st.plotly_chart(px.line(series.rename("Chosen vendor observations"), height=260), key="sf_gap_chart")
    a,b = st.columns(2)
    a.metric("Available", int(series.notna().sum()))
    b.metric("Missing", int(series.isna().sum()))
    if st.button("Ask workflow agent for gap methodology", key="sf_gap_advice"):
        _recommend(orchestrator, run["run_id"], "gap_filling")
    advice = (run["state"].get("workflow_guidance", {}).get("gap_filling") or
              run["state"].get("llm_guidance", {}).get("gap_filling", {}))
    if advice:
        st.info("Suggested method: " + advice["recommendation"] + " · " +
                advice.get("explanation", advice.get("rationale", "")))
    with st.expander("Proxy dataset for reconstruction", expanded=bool(run["state"].get("plan", {}).get("require_proxy"))):
        _proxy_input(orchestrator, run)
    detectors = ["none", *[d for d in actions("screening") if d != "rag" or cfg.construction.rag_anomaly_enabled]]
    detector = st.selectbox("Post-repair quality detector", detectors, key="sf_post_screen")
    if _stage_input(orchestrator.service, run, detector=None if detector == "none" else detector):
        return
    methods = [m for m in actions("gap_filling") if m != "rl" or cfg.construction.rl_enabled]
    if not methods:
        st.warning("Enable a gap method in the action library.")
        return
    preferred = advice.get("recommendation") if advice else run["state"].get("plan", {}).get("gap_method")
    allow_gap_override = st.checkbox(
        "Allow analyst override",
        value=False,
        key=f"sf_gap_override_{run['run_id']}",
        help="Override the workflow suggestion and explicitly choose the gap-filling method.",
    )
    method = st.selectbox("Gap-filling methodology (reviewer may override)", methods,
        index=methods.index(preferred) if preferred in methods else 0,
        disabled=not allow_gap_override,
        key=f"sf_gap_pick_{run['run_id']}")
    if method.startswith("proxy_") and not run["state"].get("proxy_series_id"):
        st.warning("Attach the proxy series before building the candidate.")
    if method == "proxy_direct":
        st.warning("Direct proxy level substitution requires an identical instrument and units.")
    allow_future = st.checkbox("Allow look-ahead (retrospective use only)", value=False,
                                disabled=method in {"forward_fill", "rolling_median", "kalman", "rl", "proxy_direct", "proxy_scaled"},
                                key="sf_gap_lookahead")
    gap_override_rationale = ""
    if allow_gap_override:
        st.success("Analyst override enabled. The suggested method remains visible, but the selected method will govern.")
        gap_override_rationale = st.text_area(
            "Gap override rationale",
            key=f"sf_gap_override_rationale_{run['run_id']}",
            help="Explain why the analyst selected a method different from the persisted suggestion.",
        )
    if st.button("Build reconstruction candidate", type="primary", key="sf_gap_build",
                 disabled=(method.startswith("proxy_") and not run["state"].get("proxy_series_id"))
                          or (allow_gap_override and not gap_override_rationale.strip())):
        try:
            orchestrator.build_candidate(run["run_id"], method=method,
                allow_lookahead=allow_future, anomaly_method=None if detector == "none" else detector,
                override_requested=allow_gap_override, suggested_value=preferred or "",
                override_rationale=gap_override_rationale)
            st.rerun()
        except (ValueError, RuntimeError, FileNotFoundError) as exc:
            st.error(str(exc))


def _comparison_figure(frame):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25])
    for col, title in [("source_selected", "Selected sources"), ("proposed", "Reconstructed")]:
        fig.add_scatter(x=frame.index, y=frame[col], name=title, row=1, col=1)
    fill = frame["was_missing"] & frame["proposed"].notna()
    fig.add_scatter(x=frame.index[fill], y=frame.loc[fill, "proposed"], mode="markers",
                    name="Filled observations", row=1, col=1)
    fig.add_scatter(x=frame.index, y=frame["difference"], name="Change", row=2, col=1)
    fig.update_layout(title="Before and after construction", height=440, hovermode="x unified")
    return fig


def _final_stage(orchestrator, run):
    st.subheader("5 · Compare output and approve final series")
    frame = orchestrator.service.compare(run["run_id"])
    metrics = run["state"].get("comparison", {})
    cells = st.columns(4)
    for col, (name, value) in zip(cells, [("Missing before", metrics.get("missing_before")),
                                          ("Missing after", metrics.get("missing_after")),
                                          ("Filled", metrics.get("filled")),
                                          ("Observed values changed", metrics.get("observed_values_changed"))]):
        col.metric(name, value)
    figure = _comparison_figure(frame)
    st.plotly_chart(figure, key="sf_active_comparison")
    st.dataframe(frame.tail(175), width="stretch", height=250)
    left, right = st.columns(2)
    left.markdown("**Before**")
    left.json(metrics.get("before", {}))
    right.markdown("**After**")
    right.json(metrics.get("after", {}))
    st.caption("Unknown missing-tick ground truth cannot be assigned an RMSE. "
               "Use volatility, missingness and a source-level anomaly review.")
    st.download_button("Download construction report (Excel)",
        export_construction_excel(orchestrator.service, run["run_id"]),
        file_name=f"construction_{run['run_id'][:8]}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    if run["stage"] == "approved":
        st.success("Final series approved, versioned and persisted in SQLite")
        st.code(run["state"]["approved_series_id"])
        return
    _stage_input(orchestrator.service, run)
    review_actions = actions("final_review")
    reviewer = st.text_input("Final reviewer", value=current_analyst(), key="sf_final_reviewer")
    reason = st.text_area("Review rationale", key="sf_final_comment")
    yes, no = st.columns(2)
    if "approve" in review_actions and yes.button("Approve and publish · Gate 2", type="primary"):
        try:
            orchestrator.review_final(run["run_id"], approve=True, actor=reviewer, comment=reason)
            st.rerun()
        except (ValueError, RuntimeError) as exc:
            st.error(str(exc))
    if "reject" in review_actions and no.button("Reject and return to gap-method selection"):
        try:
            orchestrator.review_final(run["run_id"], approve=False, actor=reviewer, comment=reason)
            st.rerun()
        except (ValueError, RuntimeError) as exc:
            st.error(str(exc))


def _history(orchestrator, config, *, suffix="history"):
    records = orchestrator.service.list_runs()
    if not records:
        st.info("No previous construction runs.")
        return
    options = [r["run_id"] for r in records]
    chosen = st.selectbox("Select run by date, asset and unique ID", options,
        format_func=lambda rid: next(f"{'Current' if r['is_current'] else 'Historical'} · {r['analyst'] or 'Unknown analyst'} · {r['created_at'][:16]} · {r['asset']} · {r['stage']} · {r.get('description') or 'No description'} · {rid[:12]}"
                                      for r in records if r["run_id"] == rid), key=f"sf_{suffix}_pick")
    run = orchestrator.service.get(chosen)
    st.write("**Run ID:**", chosen, "· **Execution mode:**", run["state"].get("workflow_mode", "deterministic"))
    if run["state"].get("description"):
        st.info(run["state"]["description"], title="Workflow description")
    st.caption(f"Started by {run['analyst'] or 'Unknown (legacy run)'} · Previous run: {run['previous_run_id'] or 'None'}")
    if not run["is_current"] and st.button("Open historical revision", key=f"resume_{chosen}"):
        st.session_state["sf_pending_construction"] = chosen
        st.rerun()
    confirm = st.checkbox("Delete this run and its stored observations", key=f"delete_confirm_{chosen}")
    if st.button("Delete selected run", disabled=not confirm, key=f"delete_run_{chosen}"):
        orchestrator.service.store.delete_construction_run(chosen)
        st.session_state["sf_pending_construction"] = "New workflow"
        st.rerun()
    if run["state"].get("merged_series_id"):
        original = orchestrator.service.store.select_series(run["state"]["merged_series_id"])
        st.plotly_chart(px.line(original.rename("Source-selected / before"), height=220), key="sf_history_before")
    if run["state"].get("proposed_series_id"):
        _historic_comparison(orchestrator, run)
    else:
        _quality_charts(orchestrator.service, run, scope="history")
    render_construction_monitor(orchestrator.service, run, config, key=f"{suffix}_{chosen[:8]}")


def _historic_comparison(orchestrator, run):
    frame = orchestrator.service.compare(run["run_id"])
    fig = _comparison_figure(frame)
    st.plotly_chart(fig, key="sf_history_comparison")
    st.dataframe(frame.tail(100), height=180, width="stretch")


def render(context) -> None:
    from stratflow.clients.context import LLMContext
    config = LLMContext.config_from(context)

    st.subheader("StratFlow · Guided Time-Series Construction")
    st.caption("LLM-agent, trained RL or deterministic modes · numerical anomaly screening · "
               "two human approval gates · audited SQLite workflow")
    active, history = st.tabs(["Current workflow", "Historical workflows"])
    with ConstructionOrchestrator(context) as orchestrator:
        with active:
            records = orchestrator.service.list_runs()
            choices = ["New workflow"] + [r["run_id"] for r in records if r["is_current"]]
            pending = st.session_state.pop("sf_pending_construction", None)
            historical = pending or st.session_state.get("sf_active_selection")
            if historical not in choices and any(r["run_id"] == historical for r in records):
                choices.append(historical)
            if pending in choices:
                st.session_state["sf_active_selection"] = pending
            if st.session_state.get("sf_active_selection") not in choices:
                remembered = st.session_state.get("sf_construction_run")
                st.session_state["sf_active_selection"] = (
                    remembered if remembered in choices else "New workflow"
                )
            run_id = st.selectbox("Create / resume", choices,
                 format_func=lambda rid: "New workflow" if rid == "New workflow" else
                            next((f"{r['asset']} · {r.get('description') or 'No description'} · {'Current' if r['is_current'] else 'Historical'} · {r['stage']} · {rid[:10]}" for r in records
                                  if r["run_id"] == rid), rid), key="sf_active_selection")
            if run_id == "New workflow":
                _stepper("new")
                # LLM mode sets the LiteLLM instance active in the service but
                # does not alter other tabs/global preferences.
                mode = st.session_state.get("sf_workflow_mode", config.construction.workflow_mode)
                dynamic = replace(config, llm=replace(config.llm, enabled=mode == "llm" and config.llm.enabled),
                                  construction=replace(config.construction,
                                                       llm_context_enabled=mode == "llm" and config.llm.enabled))
                if dynamic != config:
                    # The service is created with the effective selected model.
                    orchestrator.service.config = dynamic
                _new_run(dynamic, orchestrator)
            else:
                st.session_state["sf_construction_run"] = run_id
                run = orchestrator.service.get(run_id)
                mode = run["state"].get("workflow_mode", "deterministic")
                if mode == "llm":
                    orchestrator.service.config = replace(config,
                        llm=config.llm,
                        construction=replace(config.construction, llm_context_enabled=True))
                _stepper(run["stage"])
                st.caption(f"Workflow `{run_id}` · {run['asset']} · {mode} · {run['stage']} · {run['analyst'] or 'unknown'}")
                if run["state"].get("description"):
                    st.info(run["state"]["description"], title="Workflow description")
                if run["stage"] == "awaiting_source_selection":
                    _source_stage(config, orchestrator, run)
                elif run["stage"] == "awaiting_gap_fill":
                    _gap_stage(config, orchestrator, run)
                elif run["stage"] in {"awaiting_final_approval", "approved"}:
                    _final_stage(orchestrator, run)
                else:
                    st.error("Invalid persisted workflow stage")
                render_construction_monitor(orchestrator.service, orchestrator.service.get(run_id),
                                            config, key=f"active_{run_id[:8]}")
        with history:
            _history(orchestrator, config)
