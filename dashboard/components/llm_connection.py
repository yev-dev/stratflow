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
    """Forget Streamlit LLM overrides and model-cache session state only."""
    for key in list(st.session_state):
        if key.startswith((SESSION_PREFIX, "global_llm_", "global_embedding_", "global_px_")):
            del st.session_state[key]


def render_llm_connection(config):
    """Return AppConfig with provider/model/embedding overrides for the active tab."""
    with st.expander("LLM connection / credentials", expanded=False):
        st.caption(
            "Credential precedence: session override → ~/stratflow/.env → "
            "process environment → workspace .env. Session overrides are temporary."
        )
        st.button(
            "Refresh LLM session / clear overrides",
            on_click=reset_llm_session,
            help="Clears session credentials and selected overrides; does not edit .env.",
            use_container_width=True,
        )

        provider = st.selectbox(
            "LLM provider",
            PROVIDERS,
            index=PROVIDERS.index(config.llm.provider),
            key="sf_llm_provider",
        )

        if provider == "ollama":
            token = ""
            effective_token = None
            st.caption("Local Ollama uses no API key. Authentication is unnecessary.")
        else:
            token = st.text_input(
                "Chat / LLM session credential override",
                type="password",
                value="",
                placeholder="********" if credential_for(provider) else "Enter credential",
                key=f"sf_llm_secret_{provider}",
                help="Leave blank to use process or .env credentials.",
            )
            effective_token = credential_for(provider, token)

        st.caption(
            "Credential source: "
            + ("session override" if token
               else "environment / .env" if effective_token
               else "local server / OAuth" if provider in {"ollama", "github"}
               else "not configured")
        )
        if provider == "github":
            from stratflow.clients.provider_auth import github_copilot_status, github_copilot_login
            copilot_status = github_copilot_status(effective_token)
            if copilot_status["logged_in"]:
                st.success("GitHub Copilot OAuth login is cached.")
            else:
                if copilot_status.get("reason") == "github_token_is_not_copilot_oauth":
                    st.warning("A GitHub PAT is configured, but it is not a Copilot OAuth login.")
                else:
                    st.warning("GitHub Copilot OAuth login is not cached.")
                if st.button("Start GitHub Copilot device login", key="sf_github_copilot_login"):
                    login_result = github_copilot_login()
                    if login_result["logged_in"]:
                        st.success("GitHub Copilot login completed.")
                        st.rerun()
                    else:
                        st.error("GitHub Copilot login did not complete. "
                                 f"Error: {login_result.get('error_type', 'unknown')}")

        api_base = config.llm.api_base if provider == config.llm.provider else None
        if provider == "github":
            api_base = None
            st.caption("GitHub Copilot uses OAuth access or cached device login.")
        if provider in {"custom", "azure", "ollama"}:
            api_base = st.text_input(
                "Provider API base (optional)",
                value=(config.llm.api_base if provider == config.llm.provider
                       else "http://localhost:11434" if provider == "ollama" else ""),
                key=f"sf_llm_api_base_{provider}",
            ) or None

        cache_key = (
            provider,
            api_base,
            sha256((effective_token or "").encode()).digest(),
        )
        previous = st.session_state.get("sf_llm_model_list")
        refresh_models = st.button(
            "Refresh provider model list",
            key=f"sf_refresh_models_{provider}",
        )
        live = (previous[1]
                if previous is not None and previous[0] == cache_key
                else [])
        if refresh_models or previous is None or previous[0] != cache_key:
            discovery = replace(
                config.llm,
                px_local_url=config.llm.px_local_url,
                px_upstream_proxy=None,
                px_auto_start=False,
            )
            live = model_catalog.discover_chat_models(
                provider,
                api_base,
                effective_token,
                discovery,
                refresh=refresh_models,
            )
            st.session_state["sf_llm_model_list"] = (cache_key, live)

        available = live or model_catalog.models_for_provider(provider, config.llm)
        st.caption(
            "Models from provider cache/discovery." if live
            else "Showing configured and catalogue models. Account access may vary."
        )
        default = config.llm.model if config.llm.model in available else (
            available[0] if available else ""
        )
        selection = st.selectbox(
            "Available models",
            [*available, "Other / deployment ID…"],
            index=available.index(default) if default in available else len(available),
            key=f"sf_llm_model_{provider}",
            help="Catalogue models are suggestions, not proof of subscription access.",
        )
        model = (
            st.text_input(
                "Exact LiteLLM model ID",
                value=default,
                key=f"sf_llm_custom_{provider}",
            ) if selection == "Other / deployment ID…" else selection
        )

        selected = configure_llm(
            config.llm,
            provider=provider,
            model=model or None,
            api_base=api_base,
            api_token=effective_token,
            px_local_url=config.llm.px_local_url,
            px_upstream_proxy=None,
            px_auto_start=False,
        )
        default_mode = "standard" if selected.mode == "single" else selected.mode
        modes = ["standard", "batched", "budgeted"]
        mode = st.selectbox(
            "Request client",
            modes,
            index=modes.index(default_mode),
            key=f"sf_llm_mode_{provider}_{model}",
            help="All three clients use LiteLLM.",
        )
        enabled = st.checkbox(
            "Enable LLM for active tab",
            value=True,
            key="sf_llm_enabled",
        )
        selected = replace(selected, enabled=enabled, mode=mode)

        st.caption("Embedding connection")
        embedding_providers = ["ollama", "openai", "azure", "github", "custom"]
        original = config.embedding.credential_provider or config.embedding.model.partition("/")[0]
        original = {"github_copilot": "github", "ollama_chat": "ollama"}.get(original, original)
        embedding_provider = st.selectbox(
            "Embedding provider",
            embedding_providers,
            index=(embedding_providers.index(original)
                   if original in embedding_providers else 4),
            key="sf_llm_embed_provider",
        )

        fallback = credential_for(
            embedding_provider,
            config.embedding.api_token if embedding_provider == original else None,
        )
        embedding_override = st.text_input(
            "Embedding credential override",
            type="password",
            placeholder="********" if fallback else "Enter credential",
            key=f"sf_llm_embedding_secret_{embedding_provider}",
        )
        embedding_base = (
            config.embedding.api_base
            if embedding_provider == original
            else "http://localhost:11434" if embedding_provider == "ollama" else None
        )
        embedding_base = st.text_input(
            "Embedding endpoint",
            value=embedding_base or "",
            key=f"sf_llm_embedding_base_{embedding_provider}",
        ) or None
        embedding_secret = embedding_override or fallback

        identity = (
            embedding_provider,
            embedding_base,
            sha256((embedding_secret or "").encode()).digest(),
        )
        previous_embeddings = st.session_state.get("sf_llm_embedding_list")
        refresh_embeddings = st.button(
            "Refresh embedding model list",
            key=f"sf_refresh_embeddings_{embedding_provider}",
        )
        if refresh_embeddings or previous_embeddings is None or previous_embeddings[0] != identity:
            choices = model_catalog.embedding_models(
                embedding_provider,
                config.embedding,
                embedding_base,
                embedding_secret,
                refresh=refresh_embeddings,
            )
            st.session_state["sf_llm_embedding_list"] = (identity, choices)
        else:
            choices = previous_embeddings[1]

        manual = "Other / deployment ID…"
        chosen = st.selectbox(
            "Embedding model",
            [*choices, manual],
            index=(choices.index(config.embedding.model)
                   if config.embedding.model in choices else 0),
            key=f"sf_llm_embedding_model_{embedding_provider}",
        )
        if chosen == manual:
            chosen = st.text_input(
                "Embedding deployment or model ID",
                key=f"sf_llm_embedding_exact_{embedding_provider}",
            ).strip()

        route = {"github": "github_copilot", "custom": "openai"}.get(
            embedding_provider, embedding_provider
        )
        if chosen and not chosen.startswith(route + "/"):
            chosen = route + "/" + chosen

        embedding = replace(
            config.embedding,
            model=chosen,
            api_base=embedding_base,
            api_token=embedding_secret,
            credential_provider=embedding_provider,
        )
        st.caption(f"Selected: {selected.provider} · {selected.model} · {selected.mode}")
        st.caption(f"Workspace: {resolve_app_paths().home}")

    return replace(config, llm=selected, embedding=embedding)
