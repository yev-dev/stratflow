"""Regression checks that the distribution retains the complete project."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_full_project_layout():
    required = [
        "environment.yml", "pyproject.toml", "Makefile", "README.md", "config/base.yaml",
        "config/dev.yaml", "config/uat.yaml", "config/prod.yaml", "llm_config/prompts.yaml",
        "llm_config/agent_templates.yaml", "llm_config/agents.yaml", "dashboard/components/agent_template_form.py",
        "src/stratflow/agents/templates.py", "src/stratflow/llm_agents/workflows.py", "src/stratflow/agents/react.py",
        "src/stratflow/services/multi_series.py", "docs/ADAPTIVE_CONSTRUCTION_AGENTS.md",
        "docs/CONDA_SETUP.md", "docs/AGENT_ARCHITECTURE.md", "dashboard/app.py", "dashboard/tabs/agents.py",
        "src/stratflow/market_scenarios.py", "src/stratflow/pipeline.py",
        "src/stratflow/detectors/statistical.py",
        "src/stratflow/detectors/vector.py",
        "src/stratflow/detectors/ml.py",
        "src/stratflow/stores/base.py",
        "src/stratflow/stores/qdrant_store.py",
        "src/stratflow/stores/numpy_store.py",
        "src/stratflow/clients/llm.py", "src/stratflow/clients/embedding.py",
        "src/stratflow/clients/factory.py",
        "src/stratflow/documents/pdf.py",
        "src/stratflow/monitoring/metrics.py",
        "src/stratflow/visualization/embedding_3d.py",
        "src/stratflow/gap_filling/factory.py",
        "src/stratflow/db/sqlite_store.py", "src/stratflow/db/factory.py",
        "dashboard/tabs/anomaly.py", "dashboard/tabs/tools.py",
        "dashboard/tabs/research.py",
        "dashboard/tabs/evaluation.py",
        "dashboard/components/market_charts.py",
        "src/stratflow/services/research.py",
        "docs/WORKSPACES_0.17.0.md", "docs/RELEASE_0.17.0.md",
        "dashboard/components/analysis_state.py",
        "dashboard/tabs/document_intelligence.py", "dashboard/tabs/time_series_construction.py",
        "dashboard/components/construction_prompts.py", "dashboard/components/construction_monitor.py",
        "src/stratflow/services/construction_orchestrator.py", "src/stratflow/services/construction_prompts.py",
        "src/stratflow/gap_filling/proxies.py", "docs/THREE_MODE_CONSTRUCTION.md",
        "notebooks/26_three_mode_time_series_construction.ipynb",
        "src/stratflow/processor/workflows.py", "src/stratflow/processor/index.py",
        "src/stratflow/agents/tools.py", "src/stratflow/tools/documents.py",
        "src/stratflow/agents/contracts.py", "src/stratflow/agents/market_tools.py",
        "src/stratflow/agents/factory.py",
        "src/stratflow/market_data/base.py", "src/stratflow/market_data/factory.py",
        "src/stratflow/market_data/providers.py", "src/stratflow/market_data/charts.py",
        "src/stratflow/reporting/answers.py", "src/stratflow/visualization/market_charts.py",
        "docs/MARKET_DATA_TOOLS.md", "tests/test_market_data.py",
        "src/stratflow/utils/paths.py",
        "scripts/build_gap_notebooks.py",
        "scripts/build_advanced_notebooks.py",
        "scripts/build_rag_anomaly_notebooks.py",
        "llm_config/anomaly_instructions.yaml", "config/anomaly_batch_example.yaml",
        "src/stratflow/anomaly_rag/workflow.py",
        "scripts/build_methodology_report.py",
        "docs/METHODOLOGY_VALIDATION.md",
        "tests/test_market_scenarios.py", "tests/test_notebooks.py",
        "scripts/build_notebooks.py", "scripts/package_project.py",
        "scripts/build_rl_notebooks.py", "docs/RL_TIME_SERIES_CONSTRUCTION.md",
        "src/stratflow/rl/policy.py", "src/stratflow/rl/features.py",
        "src/stratflow/rl/environment.py", "src/stratflow/rl/training.py",
        "requirements.in", "requirements-dev.in", "stratflow.bat",
        "dashboard/components/llm_connection.py", ".github/workflows/python311.yml",
    ]
    assert not [name for name in required if not (ROOT / name).is_file()]
    for retired in ("dashboard/tabs/time_series_contraction.py",
                    "dashboard/tabs/rl_construction.py",
                    "dashboard/tabs/monitoring.py",
                    "dashboard/tabs/anomaly_rag.py"):
        assert not (ROOT / retired).exists(), f"Old duplicate page not removed: {retired}"
    assert len(list((ROOT / "notebooks").glob("*.ipynb"))) >= 27
    assert {
        package.name for package in (ROOT / "src").iterdir()
        if package.is_dir() and (package / "__init__.py").exists()
    } == {"stratflow"}


def test_conda_first_setup_has_no_virtualenv_commands():
    environment = (ROOT / "environment.yml").read_text()
    package = (ROOT / "pyproject.toml").read_text()
    assert "name: start_flow" in environment
    assert "python=3.11" in environment
    assert 'requires-python = ">=3.11,<3.12"' in package
    assert 'stratflow = "stratflow.cli:main"' in package
    assert "  - pip" in environment
    for name in ("README.md", "notebooks/README.md", "docs/CONDA_SETUP.md"):
        text = (ROOT / name).read_text()
        assert "python -m venv" not in text
        assert "source .venv" not in text
        assert "conda activate start_flow" in text
