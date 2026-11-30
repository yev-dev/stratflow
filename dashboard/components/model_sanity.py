"""Presentation-only reusable sanity control; service owns inference."""
from __future__ import annotations

import streamlit as st
from stratflow.services.llm_diagnostics import inspect_llm_connection
from stratflow.clients.context import LLMContext


def render_model_sanity(config) -> None:
    if not config.dashboard.show_llm_sanity_check:
        return
    context = LLMContext.current() or LLMContext.from_value(config, origin="service")
    with st.expander("LLM Query", expanded=False):
        st.caption(f"Current model: {config.llm.provider} / {config.llm.model}")
        st.caption("A short request only. No prices, document passages or stored workflow data are sent.")
        prompt = st.text_area("Query", value="Reply READY and confirm this model is reachable.",
                              height=90, max_chars=600, key="sf_llm_sanity_prompt")
        if st.button("Query selected LLM", key="sf_llm_sanity_run"):
            try:
                with context:
                    result = inspect_llm_connection(config.llm, prompt=prompt,
                                                    client=context.chat,
                                                    max_tokens=config.dashboard.sanity_max_tokens)
                if not result["text"]:
                    raise ValueError("Model returned an empty response")
                st.session_state["sf_llm_sanity_answer"] = result
                st.session_state.pop("sf_llm_sanity_error", None)
            except Exception as exc:
                st.session_state["sf_llm_sanity_error"] = context.diagnose(exc)
                st.session_state.pop("sf_llm_sanity_answer", None)
        if answer := st.session_state.get("sf_llm_sanity_answer"):
            st.success("Model returned a response")
            st.caption(f"Requested model: {answer['requested_model']}")
            st.caption(f"LiteLLM reported model: {answer['reported_model']}")
            if answer.get("probe_confirmed"):
                st.success("Probe token confirmed — the selected LiteLLM route round-tripped this request.")
            else:
                st.warning("Probe token was not returned; do not treat model-authored identity text as routing proof.")
            if answer["reported_model"] != answer["requested_model"]:
                st.warning("The provider normalized or substituted the requested model ID.")
            st.write(answer["text"][:2500])
            if answer.get("usage"):
                st.json(answer["usage"])
        if error := st.session_state.get("sf_llm_sanity_error"):
            st.error(error)
