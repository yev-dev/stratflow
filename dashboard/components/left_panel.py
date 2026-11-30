"""Shared left-side panel for session-scoped LLM controls."""
from __future__ import annotations

import streamlit as st

from components.llm_connection import render_llm_connection
from components.model_sanity import render_model_sanity
from components.agent_definition import render_agent_definition
from stratflow.llm_agents import AgentCatalogue


def render_left_panel(config):
    """Render LLM connection and diagnostics, then return effective config."""
    with st.sidebar:
        st.header("AI controls")
        settings = render_llm_connection(config)
        render_model_sanity(settings)
        try:
            render_agent_definition(AgentCatalogue())
        except (OSError, ValueError) as exc:
            st.warning(f"Agent definitions unavailable: {exc}")
    return settings
