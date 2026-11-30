"""Cross-platform v0.21 regression contract, no Streamlit/provider network required."""
from __future__ import annotations

import ast
import os
import sys
import types
from pathlib import Path

import pytest

from stratflow.clients.model_catalog import models_for_provider
from stratflow.clients.provider_auth import credential_for
from stratflow.config import LLMSettings, load_app_config
from stratflow.db.sqlite_store import SQLiteDBStore
from stratflow.utils.paths import resolve_app_paths
from stratflow.services.workspace_bootstrap import bootstrap_workspace

ROOT = Path(__file__).resolve().parents[1]


def test_hosted_provider_list_uses_litellm_catalogue(monkeypatch):
    fake = types.SimpleNamespace(model_cost={
        "gpt-4o-mini": {"litellm_provider": "openai", "mode": "chat"},
        "claude-sonnet-other": {"litellm_provider": "anthropic", "mode": "chat"},
        "openai/text-embedding-model": {"litellm_provider": "openai", "mode": "embedding"},
    })
    monkeypatch.setitem(sys.modules, "litellm", fake)
    available = models_for_provider("openai", LLMSettings())
    assert "openai/gpt-4o-mini" in available
    assert "openai/text-embedding-model" not in available
    assert all(name.startswith("openai/") for name in available)
    assert all(not name.startswith("anthropic/") for name in available)


def test_provider_models_fallback_to_profile_and_default():
    cfg = LLMSettings(model_profiles={"deepseek": {"deepseek/test-chat": {"client_type": "budgeted"}}})
    names = models_for_provider("deepseek", cfg)
    assert "deepseek/test-chat" in names
    assert "deepseek/deepseek-chat" in names
    with pytest.raises(ValueError, match="Unknown provider"):
        models_for_provider("invalid", cfg)


def test_env_credentials_are_loaded_from_stratflow_home_without_ui_override(
        tmp_path, monkeypatch):
    home = tmp_path / "stratflow"
    home.mkdir()
    (home / ".env").write_text("OPENAI_API_KEY=secret_from_file\n", encoding="utf-8")
    monkeypatch.setenv("STRATFLOW_HOME", str(home))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    load_app_config()
    assert credential_for("openai") == "secret_from_file"
    assert credential_for("openai", "ui_override") == "ui_override"
    assert "OPENAI_API_KEY" not in os.environ
    (home / ".env").write_text("OPENAI_API_KEY=rotated\n", encoding="utf-8")
    assert credential_for("openai") == "rotated"
    (home / ".env").write_text("", encoding="utf-8")
    assert credential_for("openai") is None
    assert resolve_app_paths().env_file == home / ".env"
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


def test_relative_sqlite_store_is_under_stratflow_home(tmp_path, monkeypatch):
    home = tmp_path / "instance"
    monkeypatch.setenv("STRATFLOW_HOME", str(home))
    with SQLiteDBStore("data/sample.db") as store:
        assert Path(store.path) == home / "data" / "sample.db"
    assert (home / "data" / "sample.db").is_file()


def test_masked_session_clear_does_not_change_env_or_unrelated_state(monkeypatch):
    fake_streamlit = types.SimpleNamespace(session_state={
        "sf_llm_secret_openai": "private_override",
        "sf_llm_model_openai": "openai/gpt-4o-mini",
        "global_llm_token_openai": "old_token",
        "global_embedding_token": "old_embed",
        "sf_llm_sanity_answer": "answer",
        "production_workflow_run": "keep_this",
    })
    monkeypatch.setitem(sys.modules, "streamlit", fake_streamlit)
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location("llm_connection_test", ROOT / "dashboard/components/llm_connection.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    module.reset_llm_session()
    assert fake_streamlit.session_state == {"production_workflow_run": "keep_this"}


def test_dashboard_uses_horizontal_lazy_tabs_not_sidebar_navigation():
    source = (ROOT / "dashboard/app.py").read_text(encoding="utf-8")
    ast.parse(source)
    assert 'st.tabs(allowed, key="sf_current_tab", on_change="rerun")' in source
    assert "st.sidebar.radio" not in source
    assert "if tab.open:" in source


def test_build_metadata_and_windows_entry_points():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'dynamic = ["dependencies"]' in text
    assert 'file = ["requirements.in"]' in text
    assert 'streamlit>=1.55,<2' in (ROOT / 'requirements.in').read_text()
    batch = (ROOT / "stratflow.bat").read_text(encoding="utf-8")
    for cmd in ("install", "deps-compile", "deps-compile-dev", "deps-sync", "ui", "test"):
        assert f":{cmd}\n" in batch
    assert 'CONDA_DEFAULT_ENV%"=="start_flow"' in batch


def test_dashboard_bootstraps_home_db(tmp_path, monkeypatch):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path / "stratflow"))
    config = load_app_config()
    home = bootstrap_workspace(config)
    assert home == tmp_path / "stratflow"
    assert (home / "data" / "stratflow.sqlite3").is_file()
    assert (home / "logs").is_dir()


def test_llm_panel_injects_masked_override_to_active_config(monkeypatch):
    """Use a fake Streamlit widget layer to exercise active config injection."""
    import contextlib
    from importlib.util import module_from_spec, spec_from_file_location

    @contextlib.contextmanager
    def expanded(*args, **kwargs):
        yield

    def selectbox(label, options, **kwargs):
        if label == "LLM provider":
            return "deepseek"
        if label == "Request client":
            return "budgeted"
        if label == "Available models":
            return "deepseek/deepseek-chat"
        return options[kwargs.get("index", 0)]

    class FakeUI:
        session_state = {}
        expander = staticmethod(expanded)

        def button(self, *args, **kwargs):
            return False

        def caption(self, *args, **kwargs):
            pass

        def selectbox(self, label, options, **kwargs):
            return selectbox(label, options, **kwargs)

        def checkbox(self, label, **kwargs):
            return True

        def text_input(self, label, **kwargs):
            if label == "Chat / LLM session credential override":
                assert kwargs.get("type") == "password"
                return "secret_ui_only"
            if label == "Embedding credential override":
                assert kwargs.get("type") == "password"
            return kwargs.get("value", "")

    monkeypatch.setitem(sys.modules, "streamlit", FakeUI())
    spec = spec_from_file_location("llm_connection_injection", ROOT / "dashboard/components/llm_connection.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.model_catalog, "discover_chat_models", lambda *args: [])
    cfg = load_app_config()
    configured = module.render_llm_connection(cfg)
    assert configured.llm.provider == "deepseek"
    assert configured.llm.model == "deepseek/deepseek-chat"
    assert configured.llm.mode == "budgeted"
    assert configured.llm.enabled is True
    assert configured.llm.api_token == "secret_ui_only"
    assert "secret_ui_only" not in repr(configured.llm)
    assert cfg.llm.api_token is None
