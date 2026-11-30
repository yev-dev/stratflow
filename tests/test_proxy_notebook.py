"""Generated proxy-index methodology notebook is always structurally valid."""

import os
from pathlib import Path

import nbformat
import pytest

FILE = Path(__file__).resolve().parents[1] / "notebooks" / "16_equity_proxy_rag.ipynb"


def test_proxy_notebook_has_real_executable_examples():
    notebook = nbformat.read(FILE, as_version=4)
    nbformat.validate(notebook)
    narrative = "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "markdown")
    assert "beta" in narrative
    assert "Causality" in narrative
    assert "drift" in narrative.lower()
    assert sum(cell.cell_type == "code" for cell in notebook.cells) >= 5


@pytest.mark.skipif(os.getenv("STRATFLOW_RUN_NOTEBOOKS") != "1", reason="Notebook kernel is opt-in")
def test_proxy_notebook_executes():
    from nbclient import NotebookClient

    notebook = nbformat.read(FILE, as_version=4)
    NotebookClient(notebook, timeout=180, kernel_name="python3",
                   resources={"metadata": {"path": str(FILE.parents[1])}}).execute()
