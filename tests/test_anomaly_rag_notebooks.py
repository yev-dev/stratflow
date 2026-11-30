"""Anomaly-RAG notebook methodology is executable, annotated and reproducible."""

import os
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = (
    "14_anomaly_rag_instruction_templates.ipynb",
    "15_anomaly_rag_drift_validation.ipynb",
)


@pytest.mark.parametrize("filename", NOTEBOOKS)
def test_anomaly_rag_notebook_methodology(filename):
    notebook = nbformat.read(ROOT / "notebooks" / filename, as_version=4)
    nbformat.validate(notebook)
    assert len(notebook.cells) >= 7
    source = "\n".join(str(cell.source) for cell in notebook.cells).lower()
    for required in ("retriev", "drift", "validation", "monitor", "seaborn", "limitation"):
        assert required in source


@pytest.mark.skipif(
    os.getenv("STRATFLOW_RUN_NOTEBOOKS") != "1", reason="Research notebook execution is opt-in",
)
@pytest.mark.parametrize("filename", NOTEBOOKS)
def test_anomaly_rag_notebook_executes(filename, monkeypatch, tmp_path):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path / "home"))
    notebook = nbformat.read(ROOT / "notebooks" / filename, as_version=4)
    NotebookClient(notebook, timeout=240, kernel_name="python3",
                   resources={"metadata": {"path": str(ROOT)}}).execute()
