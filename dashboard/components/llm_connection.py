"""Streamlit presentation for one session-scoped, shared LiteLLM configuration.

The .env is loaded by load_app_config before this view is rendered. Session
secrets never persist in YAML/SQLite. Reset clears only Streamlit state; it
never alters user-managed .env files or process-level environment variables.
"""
from __future__ import annotations

from dataclasses import replace

from hashlib import sha256

import streamlit as st

from stratflow.clients import configure_llm
from stratflow.clients import model_catalog
from stratflow.clients.provider_auth import PROVIDERS, credential_for
from stratflow.utils.paths import resolve_app_paths

SESSION_PREFIX = "sf_llm_"


def reset_llm_session() -> None:
    """Forget all Streamlit LLM overrides (including masked credentials)."""
    for key in list(st.session_state):
        if key.startswith((SESSION_PREFIX, "global_llm_", "global_embedding_", "global_px_")):
            del st.session_state[key]


def render_llm_connection(config):
    """Return an AppConfig with model/provider/secret overrides for active tab."""
    with st.expander("LLM connection / credentials", expanded=False):
        st.caption("Credential precedence: session override → process environment → "
                   "~/stratflow/.env → workspace .env. Session overrides are temporary.")
        st.button("Refresh LLM session / clear overrides", on_click=reset_llm_session,
                  help="Clears session credentials and selected overrides; does not edit .env.",
                  use_container_width=True)
        provider = st.selectbox("LLM provider", PROVIDERS,
                index=PROVIDERS.index(config.llm.provider), key="sf_llm_provider")
        if provider == "ollama":
            token = ""
            effective_token = None
            st.caption("Local Ollama uses no API key. Authentication is unnecessary.")
        else:
            token = st.text_input("Chat / LLM session credential override", type="password", value="",
                                  placeholder="********" if credential_for(provider) else "Enter credential",
                                  key=f"sf_llm_secret_{provider}",
                                  help="For chat/completion models. Leave blank to use process or .env credentials.")
            effective_token = credential_for(provider, token)
        st.caption("Credential source: " + ("session override" if token else
                   "environment / .env" if effective_token else
                   "local server / OAuth" if provider in {"ollama", "github", "github_proxied"}
                   else "not configured"))
        api_base = config.llm.api_base if provider == config.llm.provider else None
        if provider in {"github", "github_proxied"}:
            api_base = None
            if provider == "github":
                st.caption("Direct GitHub Copilot: uses your OAuth access token or cached device login; no corporate proxy is used.")
            else:
                st.caption("Corporate GitHub Copilot: uses Px and the configured upstream proxy.")
        if provider in {"custom", "azure", "ollama"}:
            api_base = st.text_input("Provider API base (optional)",
                value=config.llm.api_base if provider == config.llm.provider else
                      "http://localhost:11434" if provider == "ollama" else "",
                key=f"sf_llm_api_base_{provider}") or None

        px_local = config.llm.px_local_url
        px_upstream = config.llm.px_upstream_proxy
        px_auto = config.llm.px_auto_start
        if provider == "github_proxied":
            px_local = st.text_input("Px local endpoint", value=px_local,
                                     key="sf_llm_px_local")
            px_upstream = st.text_input("Px upstream proxy", value=px_upstream or "",
                                        key="sf_llm_px_upstream") or None
            px_auto = st.checkbox("Launch Px automatically", value=px_auto,
                                  key="sf_llm_px_auto")
        cache_key = (provider, api_base, px_local, px_upstream, px_auto, sha256((effective_token or "").encode()).digest())
        previous = st.session_state.get("sf_llm_model_list")
        if previous is None or previous[0] != cache_key:
            discovery = replace(config.llm, px_local_url=px_local, px_upstream_proxy=px_upstream,
                                px_auto_start=px_auto)
            live = model_catalog.discover_chat_models(provider, api_base, effective_token, discovery)
            st.session_state["sf_llm_model_list"] = (cache_key, live)
        else:
            live = previous[1]
        available = live or model_catalog.models_for_provider(provider, config.llm)
        st.caption("Models reported by the provider." if live else
                   "Showing configured and catalogue models. Account access may vary.")
        default = config.llm.model if config.llm.model in available else available[0]
        selection = st.selectbox("Available models", [*available, "Other / deployment ID…"],
                index=available.index(default) if default in available else len(available),
                key=f"sf_llm_model_{provider}",
                help="Catalogue models are suggestions, not proof of subscription access.")
        model = (st.text_input("Exact LiteLLM model ID", value=default,
                key=f"sf_llm_custom_{provider}") if selection == "Other / deployment ID…"
                else selection)
        selected = configure_llm(config.llm, provider=provider, model=model or None,
            api_base=api_base, api_token=effective_token, px_local_url=px_local,
            px_upstream_proxy=px_upstream, px_auto_start=px_auto)
        default_mode = "standard" if selected.mode == "single" else selected.mode
        modes = ["standard", "batched", "budgeted"]
        mode = st.selectbox("Request client", modes, index=modes.index(default_mode),
                            key=f"sf_llm_mode_{provider}_{model}", help="All three clients use LiteLLM.")
        enabled = st.checkbox("Enable LLM for active tab", value=True,
                              key="sf_llm_enabled")
        selected = replace(selected, enabled=enabled, mode=mode)
        st.caption("Embedding connection")
        providers = ["ollama", "openai", "azure", "github", "custom"]
        original = config.embedding.credential_provider or config.embedding.model.partition("/")[0]
        original = {"github_copilot": "github", "ollama_chat": "ollama"}.get(original, original)
        ep = st.selectbox("Embedding provider", providers,
                          index=providers.index(original) if original in providers else 4,
                          key="sf_llm_embed_provider")
        fallback = credential_for(ep, config.embedding.api_token if ep == original else None)
        override = st.text_input("Embedding credential override", type="password",
                                 placeholder="********" if fallback else "Enter credential",
                                 key=f"sf_llm_embedding_secret_{ep}")
        base = config.embedding.api_base if ep == original else (
            "http://localhost:11434" if ep == "ollama" else None)
        base = st.text_input("Embedding endpoint", value=base or "",
                             key=f"sf_llm_embedding_base_{ep}") or None
        secret = override or fallback
        identity = (ep, base, sha256((secret or "").encode()).digest())
        previous = st.session_state.get("sf_llm_embedding_list")
        if previous is None or previous[0] != identity:
            choices = model_catalog.embedding_models(ep, config.embedding, base, secret)
            st.session_state["sf_llm_embedding_list"] = (identity, choices)
        else:
            choices = previous[1]
        manual = "Other / deployment ID…"
        chosen = st.selectbox("Embedding model", [*choices, manual],
                              index=choices.index(config.embedding.model)
                              if config.embedding.model in choices else 0,
                              key=f"sf_llm_embedding_model_{ep}")
        if chosen == manual:
            chosen = st.text_input("Embedding deployment or model ID",
                                   key=f"sf_llm_embedding_exact_{ep}").strip()
        route = {"github": "github_copilot", "custom": "openai"}.get(ep, ep)
        if chosen and not chosen.startswith(route + "/"):
            chosen = route + "/" + chosen
        embedding = replace(config.embedding, model=chosen, api_base=base, api_token=secret,
                            credential_provider=ep)
        st.caption(f"Selected: {selected.provider} · {selected.model} · {selected.mode}")
        st.caption(f"Workspace: {resolve_app_paths().home}")
    return replace(config, llm=selected, embedding=embedding)
