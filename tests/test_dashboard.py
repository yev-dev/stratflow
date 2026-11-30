"""Smoke-test the four consolidated Streamlit workspaces when UI runtime exists.

LangGraph and Streamlit are required application dependencies; these tests skip
only in minimal/offline environments that lack them.
"""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("langgraph")
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


def _open(monkeypatch, tmp_path, page: str) -> AppTest:
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path / "stratflow"))
    app = AppTest.from_file(str(APP)).run(timeout=60)
    assert not app.exception
    # Streamlit >=1.55 tracks active horizontal tabs with a session key.
    app.session_state["sf_current_tab"] = page
    app.run(timeout=60)
    assert not app.exception
    return app


def test_navigation_has_four_clear_workspaces(monkeypatch, tmp_path):
    app = _open(monkeypatch, tmp_path, "Research & Experimentation")
    assert not any(x.label == "Dashboard tab" for x in app.radio)
    assert len(app.get("tab")) == 6
    assert any(x.label == "Compare gap-filling methods" for x in app.button)


def test_research_comparison_and_frequency_conversion(monkeypatch, tmp_path):
    app = _open(monkeypatch, tmp_path, "Research & Experimentation")
    next(x for x in app.button if x.label == "Compare gap-filling methods").click().run(timeout=80)
    assert not app.exception
    assert any(x.label == "Download method comparison" for x in app.get("download_button"))
    next(x for x in app.button if x.label == "Preview resampling").click().run(timeout=80)
    assert not app.exception


def test_evaluation_drift(monkeypatch, tmp_path):
    app = _open(monkeypatch, tmp_path, "Model Evaluation")
    next(x for x in app.button if x.label == "Measure distribution drift").click().run(timeout=80)
    assert not app.exception
    assert any(x.label == "PSI" for x in app.metric)


def test_anomaly_workbench_has_all_method_choices(monkeypatch, tmp_path):
    app = _open(monkeypatch, tmp_path, "Anomaly Detection")
    detector = next(x for x in app.selectbox if x.label == "Anomaly method")
    assert set(detector.options) == {"statistical", "ml", "vector", "rag", "proxy_rag"}
    assert any(x.label == "Run anomaly detection" for x in app.button)


def test_document_intelligence_workspace_has_library_and_search(monkeypatch, tmp_path):
    app = _open(monkeypatch, tmp_path, "Document Intelligence")
    assert any("Document Intelligence" in x.value for x in app.get("subheader"))
    assert any(x.label == "Run Document Intelligence workflow" for x in app.button)


def test_refresh_clears_override_and_reloads_rotated_key(monkeypatch, tmp_path):
    from stratflow.clients import model_catalog
    home = tmp_path / "stratflow"
    home.mkdir()
    monkeypatch.setenv("STRATFLOW_HOME", str(home))
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_TOKEN", raising=False)
    dotenv = home / ".env"
    dotenv.write_text("DEEPSEEK_TOKEN=first\n")
    calls = []

    def discover(provider, endpoint, token, settings):
        calls.append((provider, token))
        return ["deepseek/test"] if provider == "deepseek" else []

    monkeypatch.setattr(model_catalog, "discover_chat_models", discover)
    app = AppTest.from_file(str(APP)).run(timeout=60)
    app.selectbox(key="sf_llm_provider").select("deepseek").run()
    assert calls[-1] == ("deepseek", "first")
    assert app.selectbox(key="sf_llm_model_deepseek").value == "deepseek/test"
    secret = app.text_input(key="sf_llm_secret_deepseek")
    assert secret.value == "" and secret.proto.type == 1
    secret.input("override").run()
    assert calls[-1] == ("deepseek", "override")
    dotenv.write_text("DEEPSEEK_TOKEN=rotated\n")
    next(b for b in app.button if b.label.startswith("Refresh LLM session")).click().run()
    app.selectbox(key="sf_llm_provider").select("deepseek").run()
    assert not app.exception
    assert calls[-1] == ("deepseek", "rotated")
    assert app.text_input(key="sf_llm_secret_deepseek").value == ""


def test_rag_investigation_runs_from_existing_tab(monkeypatch, tmp_path):
    app = _open(monkeypatch, tmp_path, "Anomaly Detection")
    app.checkbox(key="sf_llm_enabled").uncheck().run()
    app.selectbox(key="anom_method").select("rag").run()
    editor = next(w for w in app.text_area if w.label == "Investigation instructions")
    editor.input(editor.value.replace("top_k_similar_windows: 4", "top_k_similar_windows: 3")).run()
    app.button(key="anom_run").click().run(timeout=60)
    assert not app.exception and not app.error
    assert any(w.label == "Download RAG investigation" for w in app.get("download_button"))


def test_proxy_rag_with_aligned_example(monkeypatch, tmp_path):
    app = _open(monkeypatch, tmp_path, "Anomaly Detection")
    app.checkbox(key="sf_llm_enabled").uncheck().run()
    app.selectbox(key="anom_method").select("proxy_rag").run()
    app.button(key="anom_run").click().run(timeout=60)
    assert not app.exception and not app.error
    assert any(w.label == "Download investigation report" for w in app.get("download_button"))
