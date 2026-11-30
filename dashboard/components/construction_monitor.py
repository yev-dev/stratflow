"""Reusable persisted workflow evidence panel; never displays hidden model CoT."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
import streamlit as st
from stratflow.utils.logging import configure_logging
from stratflow.services.llm_responses import normalize_response


def render_construction_monitor(service, run: dict, config, *, key: str = "construction") -> None:
    with st.expander("Workflow monitoring, observable LLM decisions and audit", expanded=False):
        workflow, evidence, reasoning, logs = st.tabs([
            "Workflow events", "Agent decisions", "Agent Reasoning", "Logs & exports"])
        with workflow:
            events = run.get("events", [])
            for event in events:
                if event["event"].startswith("stage_instruction_"):
                    with st.expander(f"{event['event']} · {event['actor']} · {event['created_at']}"):
                        st.json(event["details"])
            st.dataframe(pd.DataFrame([{**e, "details": json.dumps(e["details"])} for e in events]), height=260, width="stretch", hide_index=True)
            st.download_button("Download workflow events", json.dumps(events, indent=2).encode(),
                file_name=f"{run['run_id']}_workflow.json", key=f"{key}_events")
            lineage = service.store.get_construction_lineage(run["run_id"])
            if lineage:
                st.caption("Per-timestamp source lineage (data remains inside SQLite)")
                st.dataframe(pd.DataFrame(lineage).tail(80), height=190, width="stretch")
        with evidence:
            rows = service.store.get_construction_reasoning(run["run_id"])
            st.caption("Recorded model recommendations, tool observations and reviewer-visible "
                       "rationale. Hidden chain-of-thought is not available or stored.")
            if rows:
                pick = st.selectbox("Recorded decision", range(len(rows)), index=len(rows)-1,
                    format_func=lambda i: f"{rows[i]['stage']} · {rows[i]['agent']} · {rows[i]['created_at'][:19]}",
                    key=f"{key}_decision")
                decision = rows[pick]
                st.write(decision["recommendation"], "·", decision["explanation"])
                for call in decision["evidence"].get("provider_calls", []):
                    st.caption(f"{call['model']} · {call['action']} · "
                               f"input {call['input_tokens']} · output {call['output_tokens']} · "
                               f"reasoning tokens {call['reasoning_tokens']}")
                    if call.get("reasoning_summary"):
                        st.write(call["reasoning_summary"])
            else:
                st.info("No recommendations recorded for this workflow.")
            traces = service.store.stage_traces(run["run_id"])
            if traces:
                selected = st.selectbox("Stage execution", range(len(traces)), key=f"{key}_trace",
                    format_func=lambda i: f"{traces[i]['stage']} · {traces[i]['trace_id'][:12]}")
                st.dataframe(traces[selected]["events"], hide_index=True, width="stretch")
                dataset = {"run_id": run["run_id"], "analyst": run.get("analyst"),
                           "workflow_mode": run["state"].get("workflow_mode"),
                           "quality_evidence": [{"source": c["source"], "quality": c["quality"]}
                                                for c in run["candidates"]],
                           "decisions": rows, "review_events": run["events"], "traces": traces}
                st.download_button("Export run for training (JSONL)", json.dumps(dataset, default=str) + "\n",
                                   file_name=f"{run['run_id']}_training.jsonl", key=f"{key}_training")
            jsonl = "\n".join(json.dumps(x, default=str) for x in rows) + "\n"
            st.download_button("Download decision trace (.jsonl)", jsonl,
                file_name=f"{run['run_id']}_decisions.jsonl", mime="application/x-ndjson",
                key=f"{key}_reasoning")
        with reasoning:
            rows = service.store.get_construction_reasoning(run["run_id"])
            st.caption("Persisted, reviewer-visible agent rationale and final response. "
                       "Hidden chain-of-thought is neither available nor stored.")
            if not rows:
                st.info("Apply LLM instructions or request a workflow recommendation to record agent reasoning.")
            else:
                selected = st.selectbox(
                    "Agent reasoning record", range(len(rows)), index=len(rows) - 1,
                    format_func=lambda i: f"{rows[i]['stage']} · {rows[i]['agent']} · {rows[i]['created_at'][:19]}",
                    key=f"{key}_agent_reasoning_record",
                )
                decision = rows[selected]
                st.markdown(f"**Agent:** {decision['agent']}  ")
                st.markdown(f"**Model:** `{decision['model']}` · **Mode:** {decision['mode']}  ")
                st.markdown(f"**Decision:** {decision['recommendation']}")
                st.write(decision["explanation"])
                details = decision.get("evidence") or {}
                if details.get("extraction_warning"):
                    st.warning(details["extraction_warning"])
                if details.get("provider_summary"):
                    st.markdown("#### Provider-visible reasoning summary")
                    st.write(details["provider_summary"])
                raw_text = details.get("raw_response") or details.get("llm_response") or ""
                normalized = details.get("normalized_response")
                provider_calls = details.get("provider_calls") or []
                if not normalized and provider_calls:
                    normalized = provider_calls[-1].get("normalized_response") or provider_calls[-1].get("response")
                if not raw_text and provider_calls:
                    raw_text = provider_calls[-1].get("raw_response", "")
                if normalized is None and raw_text:
                    normalized = normalize_response(raw_text)["normalized_response"]
                if raw_text or normalized is not None:
                    raw, readable = st.tabs(["Raw", "Normalized"])
                    with raw:
                        st.code(raw_text or "Raw text was not stored in this legacy record.",
                                language="json", wrap_lines=True)
                    with readable:
                        if normalized is not None:
                            st.json(normalized, expanded=True)
                        else:
                            st.warning("No normalized JSON is available for this record.")
                if details.get("provider_calls"):
                    st.markdown("#### Tool and action observations")
                    for call in details["provider_calls"]:
                        st.json(call, expanded=False)
                if details.get("plan"):
                    st.markdown("#### Validated plan")
                    st.json(details["plan"], expanded=True)
                st.caption("This tab reads durable construction reasoning records from SQLite.")
        with logs:
            paths = configure_logging(config.logging)
            st.caption("Rotating application and LLM logs are stored under "
                       f"`{config.logging.directory}`.")
            st.caption("Shared runtime logs may include other sessions; cross-user "
                       "downloads require a privileged configuration setting.")
            if config.logging.allow_app_log_download:
                for label, path in paths.items():
                    if Path(path).is_file():
                        st.download_button(f"Download {label} log", Path(path).read_bytes(),
                            file_name=Path(path).name, key=f"{key}_{label}_logs")
