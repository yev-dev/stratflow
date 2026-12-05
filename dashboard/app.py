"""StratFlow workspace: standard horizontal tabs and one shared LiteLLM session.

All business logic remains in services. Streamlit >=1.55 gives tabs an `.open`
property when on_change='rerun', allowing lazy execution of only the active tab.
"""
from uuid import uuid4
import streamlit as st
from stratflow.clients.context import LLMContext, AIContext

from stratflow.config import load_app_config
from stratflow.utils.logging import configure_logging
from stratflow.services.workspace_bootstrap import bootstrap_workspace
from components.left_panel import render_left_panel
from components.llm_trace_panel import render_llm_trace_panel
from tabs import (agents, anomaly, document_intelligence, evaluation, research,
                  time_series_construction, tools)

PAGES = {
    "Time-Series Construction": time_series_construction.render,
    "Research & Experimentation": research.render,
    "Model Evaluation": evaluation.render,
    "Anomaly Detection": anomaly.render,
    "Document Intelligence": document_intelligence.render,
    "Agents & workflows": agents.render,
    "Tools": tools.render,
    "Tools and diagnostics": tools.render,
}

st.set_page_config(page_title="StratFlow", page_icon="📈", layout="wide")
st.caption("Unified Production & Research Workspace · governed data · AI agents · analytics")
try:
    settings = load_app_config()
except (ValueError, OSError) as exc:
    st.error(f"Invalid configuration: {exc}")
    st.stop()
@st.cache_resource(show_spinner=False)
def _prepare_workspace(db_path: str, _settings):
    return bootstrap_workspace(_settings)

_prepare_workspace(settings.database.sqlite_path, settings)
configure_logging(settings)
settings = render_left_panel(settings)

allowed = list(settings.dashboard.enabled_tabs)
if st.session_state.get("sf_current_tab") not in allowed:
    st.session_state["sf_current_tab"] = settings.dashboard.default_tab
workspaces = st.tabs(allowed, key="sf_current_tab", on_change="rerun")
for name, tab in zip(allowed, workspaces):
    with tab:
        if tab.open:
            context = LLMContext(
                settings,
                st.session_state.setdefault("workflow_session_id", uuid4().hex),
                origin="ui",
                active_tab=name,
                activation_confirmed=True,
            )
            ai_context = AIContext.from_config(context.config,
                session_id=context.session_id, origin="ui",
                active_tab=name, activation_confirmed=True)
            with ai_context:
                PAGES[name](ai_context.llm)
st.caption("Research prototype. Validate detected events and imputed ticks with independent source data.")
st.divider()
render_llm_trace_panel(settings)
