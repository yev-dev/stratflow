"""Validate six gap-filling methodology notebooks and optional execution."""

import os
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
METHODS = (
    "forward_fill", "linear", "time", "rolling_median", "kalman", "random_forest",
)


@pytest.mark.parametrize("number,method", list(enumerate(METHODS, start=6)))
def test_gap_notebook_schema_and_explanation(number, method):
    path = ROOT / "notebooks" / f"{number:02d}_gap_{method}.ipynb"
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    sources = "\n".join(str(c.source) for c in notebook.cells)
    assert len(notebook.cells) >= 12
    assert f'METHOD = "{method}"' in sources
    assert "generate_market_case" in sources
    assert "sns.lineplot" in sources
    assert "MAE" in sources and "RMSE" in sources


@pytest.mark.skipif(
    os.getenv("STRATFLOW_RUN_NOTEBOOKS") != "1",
    reason="Notebook kernels are opt-in",
)
@pytest.mark.parametrize("number,method", list(enumerate(METHODS, start=6)))
def test_gap_notebook_executes(number, method):
    path = ROOT / "notebooks" / f"{number:02d}_gap_{method}.ipynb"
    notebook = nbformat.read(path, as_version=4)
    NotebookClient(
        notebook, timeout=180, kernel_name="python3",
        resources={"metadata": {"path": str(ROOT)}},
    ).execute()
