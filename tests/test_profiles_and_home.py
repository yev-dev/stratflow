"""Application home, layered profiles and automatic dotenv configuration."""

import os

import pytest

from stratflow.config import load_app_config
from stratflow.utils.paths import initialize_home, resolve_app_paths, resolve_home_path


def test_initialize_home_creates_expected_layout(monkeypatch, tmp_path):
    home = tmp_path / "isolated_stratflow"
    monkeypatch.setenv("STRATFLOW_HOME", str(home))
    paths = initialize_home()
    assert paths.home == home
    assert paths.env_file.is_file()
    for directory in ("data", "reports", "uploads", "documents"):
        assert (home / directory).is_dir()
    assert resolve_home_path("data/demo.sqlite3") == str(home / "data/demo.sqlite3")
    assert resolve_home_path(":memory:") == ":memory:"
    assert resolve_app_paths().data == home / "data"
    paths.env_file.write_text("STRATFLOW_PROFILE=uat\n", encoding="utf-8")
    initialize_home()
    assert "uat" in paths.env_file.read_text(encoding="utf-8")


def test_profiles_are_merged_without_writing_to_project(monkeypatch, tmp_path):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path / "stratflow"))
    monkeypatch.delenv("STRATFLOW_PROFILE", raising=False)
    monkeypatch.delenv("STRATFLOW_CONFIG", raising=False)
    for selected in ("dev", "data", "uat", "prod"):
        config = load_app_config(profile=selected)
        assert config.profile == selected
        assert config.database.sqlite_path == str(tmp_path / "stratflow" / "data" /
                                                   "stratflow.sqlite3")
    assert load_app_config(profile="uat").rag.top_k == 8
    assert load_app_config(profile="prod").llm.enabled is False


def test_explicit_override_and_environment_priority(monkeypatch, tmp_path):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path))
    monkeypatch.setenv("STRATFLOW_LLM_MODEL", "ollama_chat/override")
    path = tmp_path / "override.yaml"
    path.write_text("rag:\n  top_k: 3\nllm:\n  model: ollama_chat/from-yaml\n")
    loaded = load_app_config(path, profile="uat")
    assert loaded.rag.top_k == 3
    assert loaded.llm.model == "ollama_chat/override"
    with pytest.raises(ValueError, match="Unknown profile"):
        load_app_config(profile="wrong")


def test_env_file_profile_is_loaded(monkeypatch, tmp_path):
    paths = resolve_app_paths(tmp_path / "home", create=True)
    paths.env_file.write_text("STRATFLOW_PROFILE=uat\n", encoding="utf-8")
    monkeypatch.setenv("STRATFLOW_HOME", str(paths.home))
    monkeypatch.delenv("STRATFLOW_PROFILE", raising=False)
    try:
        config = load_app_config()
        assert config.profile == "uat"
        assert config.rag.top_k == 8
    finally:
        os.environ.pop("STRATFLOW_PROFILE", None)

