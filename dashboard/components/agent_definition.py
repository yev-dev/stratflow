"""Reusable specialist-agent selection and YAML definition display."""
from __future__ import annotations

import streamlit as st
import yaml

from stratflow.llm_agents import AgentCatalogue

AGENT_STATE_KEY = "sf_selected_agent_id"


def agent_definition_text(agent_id: str, catalogue: AgentCatalogue) -> str:
    """Serialize the selected agent using a stable, human-readable YAML shape."""
    agent = catalogue.agents[agent_id]
    definition = {
        "name": agent.name,
        "goal": agent.goal,
        "description": agent.description,
        "profile": agent.profile,
        "tools": list(agent.tools),
        "default_tools": list(agent.default_tools),
        "outputs": list(agent.outputs),
        "human_in_loop": {
            "eligible": agent.hitl_eligible,
            "default_required": agent.approval_required_by_default,
        },
        "implementation": agent.implementation,
    }
    return yaml.safe_dump(
        definition,
        sort_keys=False,
        allow_unicode=True,
        width=56,
        default_flow_style=False,
    ).rstrip()


def selected_agent_id(default: str = "anomaly_detection", *,
                     allowed_ids: tuple[str, ...] | None = None,
                     update_session: bool = False) -> str:
    """Return the shared selected agent, normalizing stale session state."""
    selected = st.session_state.get(AGENT_STATE_KEY)
    if allowed_ids is not None and selected not in allowed_ids:
        selected = default if default in allowed_ids else allowed_ids[0]
        if update_session:
            st.session_state[AGENT_STATE_KEY] = selected
    return selected or default


def render_agent_definition(catalogue: AgentCatalogue, *,
                            allowed_ids: tuple[str, ...] | None = None,
                            default: str = "anomaly_detection",
                            expanded: bool = False) -> str:
    """Render one shared selector and wrapped YAML definition in the sidebar."""
    options = tuple(allowed_ids or catalogue.agents)
    if not options:
        raise ValueError("No specialist agents are available")
    selected_agent_id(default, allowed_ids=options, update_session=True)
    agent_id = st.selectbox(
        "Specialist agent",
        options,
        format_func=lambda key: catalogue.agents[key].name,
        key=AGENT_STATE_KEY,
        help="Selection is shared by all dashboard workflows and tabs.",
    )
    render_selected_agent_definition(
        agent_id, catalogue, expanded=expanded, key_prefix="sidebar")
    return agent_id


def render_selected_agent_definition(agent_id: str, catalogue: AgentCatalogue, *,
                                     expanded: bool = False,
                                     key_prefix: str = "workflow") -> None:
    """Render only the YAML definition for an already-selected agent."""
    if agent_id not in catalogue.agents:
        raise ValueError(f"Unknown specialist agent: {agent_id}")
    text = agent_definition_text(agent_id, catalogue)
    with st.expander("Agent definition (YAML)", expanded=expanded):
        st.caption("Read-only catalogue view. Wrapped to fit the panel width.")
        if st.button(
            "Enlarge definition",
            icon=":material/open_in_full:",
            key=f"sf_enlarge_agent_definition_{key_prefix}_{agent_id}",
        ):
            _show_enlarged_agent_definition(agent_id, text)
        st.text_area(
            "Selected agent definition",
            value=text,
            height=min(420, max(180, 18 * len(text.splitlines()))),
            disabled=True,
            label_visibility="collapsed",
            key=f"sf_agent_definition_{key_prefix}_{agent_id}",
        )


@st.dialog("Agent definition (YAML)", width="large")
def _show_enlarged_agent_definition(agent_id: str, text: str) -> None:
    st.caption(f"Read-only definition for `{agent_id}`")
    st.text_area(
        "Enlarged agent definition",
        value=text,
        height=680,
        disabled=True,
        label_visibility="collapsed",
        key=f"sf_enlarged_agent_definition_{agent_id}",
    )
