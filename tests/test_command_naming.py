"""Ensure user-facing commands are consistent without renaming imports or stored data."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_environment_and_console_scripts():
    assert "name: start_flow" in (ROOT / "environment.yml").read_text()
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert data["project"]["requires-python"] == ">=3.11,<3.12"
    assert data["project"]["scripts"] == {
        "stratflow": "stratflow.cli:main",
        "stratflow_batch": "stratflow.anomaly_rag.batch:main",
        "stratflow_rl": "stratflow.rl.cli:main",
        "stratflow_agents": "stratflow.llm_agents.cli:main",
        "stratflow_construct": "stratflow.services.construction_cli:main",
        "stratflow_excel": "stratflow.excel.cli:main",
    }
    assert (ROOT / "src" / "stratflow" / "__init__.py").exists()


def test_documentation_cli_examples():
    for file in [ROOT / "README.md", ROOT / "docs" / "CONDA_SETUP.md", ROOT / "notebooks" / "README.md"]:
        text = file.read_text()
        assert "conda activate start_flow" in text
        assert "conda activate stratflow" not in text
    assert "stratflow --" in (ROOT / "README.md").read_text()
