"""Presentation-state hygiene: prevent stale research/evaluation displays.

The fingerprint is local UI bookkeeping. It is never logged, persisted, sent to
an LLM or used as an input into any numerical model.
"""
from __future__ import annotations

from hashlib import sha256
import streamlit as st


def upload_identity(upload) -> tuple[str, str] | None:
    """Identify changed CSV content even when its filename does not change."""
    return ((upload.name, sha256(upload.getvalue()).hexdigest()) if upload is not None
            else None)


def clear_results_on_change(scope: str, inputs: tuple, result_keys: tuple[str, ...]) -> None:
    """Remove only specified cached widget outputs when the input context changes."""
    identity = repr(inputs)
    state_key = f"{scope}_current_input"
    if st.session_state.get(state_key) != identity:
        for key in result_keys:
            st.session_state.pop(key, None)
        st.session_state[state_key] = identity
