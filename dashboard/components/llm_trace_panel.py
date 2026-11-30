"""Reusable Streamlit view for request-scoped, privacy-conscious LLM traces."""
from __future__ import annotations


import pandas as pd
import streamlit as st

from stratflow.monitoring.llm_trace import TraceRecorder
from stratflow.utils.logging import configure_logging

_HISTORY_KEY = "stratflow_llm_trace_history"


def remember_trace(recorder: TraceRecorder, *, limit: int = 20) -> None:
    """Store only this user's Streamlit-session telemetry, not other users' logs."""
    items = st.session_state.setdefault(_HISTORY_KEY, [])
    items.insert(0, {"trace_id": recorder.trace_id, "workflow": recorder.workflow,
                     "events": list(recorder.events), "jsonl": recorder.to_jsonl()})
    del items[limit:]


def render_llm_trace_panel(config) -> None:
    """Bottom-of-dashboard collapse panel, including a download for each run."""
    with st.expander("LLM monitoring / ReAct execution trace", expanded=False):
        st.caption("Observable agent decisions, tool names, elapsed time and token usage. "
                   "No hidden reasoning, raw price arrays, document passages, "
                   "prompts or credentials are recorded.")
        history = [row for row in st.session_state.get(_HISTORY_KEY, [])
                   if row["workflow"] != "llm_sanity_check"]
        if not history:
            st.info("No LLM workflow traced in this dashboard session yet. "
                    "Run Document Intelligence or an optional construction investigation.")
        else:
            choices = list(range(len(history)))
            selected = st.selectbox("Run", choices,
                                    format_func=lambda i: (
                                        f"{history[i]['workflow']} · "
                                        f"{history[i]['trace_id'][:12]} · "
                                        f"{len(history[i]['events'])} events"),
                                    key="stratflow_trace_selector")
            record = history[selected]
            st.dataframe(pd.DataFrame(record["events"]), height=320, hide_index=True,
                         width="stretch")
            st.download_button("Download selected LLM trace (.jsonl)",
                               data=record["jsonl"].encode("utf-8"),
                               file_name=f"stratflow_trace_{record['trace_id']}.jsonl",
                               mime="application/x-ndjson",
                               key=f"stratflow_trace_download_{record['trace_id']}")
        locations = configure_logging(config.logging)
        st.caption(f"Rotating application logs: `{locations['app']}`  ·  "
                   f"ReAct traces: `{locations['trace']}`")
        if config.logging.enabled and config.logging.allow_app_log_download:
            for log_kind, path in locations.items():
                if path.is_file():
                    st.download_button(f"Download current {log_kind} log",
                                       data=path.read_bytes(), file_name=path.name,
                                       mime="application/x-ndjson" if log_kind == "trace"
                                       else "text/plain", key=f"stratflow_download_{log_kind}_log")
