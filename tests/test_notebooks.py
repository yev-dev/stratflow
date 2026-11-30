"""Check notebook source and execute all five full analytical workflows."""

import os
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    "fx_spot": "01_fx_spot_prices.ipynb",
    "fx_vol": "02_fx_implied_volatility.ipynb",
    "equity": "03_equity_prices.ipynb",
    "equity_vol": "04_equity_implied_volatility.ipynb",
    "bond": "05_bond_prices.ipynb",
}


@pytest.mark.parametrize("kind,filename", CASES.items())
def test_notebook_schema_and_content(kind, filename):
    notebook = nbformat.read(ROOT / "notebooks" / filename, as_version=4)
    nbformat.validate(notebook)
    assert len(notebook.cells) >= 12
    sources = "\n".join(str(cell.source) for cell in notebook.cells)
    assert f'generate_market_case("{kind}"' in sources
    assert 'vector_backend="qdrant"' in sources
    assert 'detector=method' in sources
    assert 'RUN_LOCAL_LLM = False' in sources
    assert 'from stratflow.plots import plot_series, plot_detector_comparison' in sources
    assert 'plotly' not in sources.lower()


@pytest.mark.skipif(
    os.getenv("STRATFLOW_RUN_NOTEBOOKS") != "1",
    reason="Notebook kernels are opt-in: make test-notebooks",
)
@pytest.mark.parametrize("kind,filename", CASES.items())
def test_notebook_executes_without_error(kind, filename):
    notebook = nbformat.read(ROOT / "notebooks" / filename, as_version=4)
    result = NotebookClient(
        notebook, timeout=120, kernel_name="python3",
        resources={"metadata": {"path": str(ROOT)}},
    ).execute()
    assert not any(
        output.output_type == "error"
        for cell in result.cells if cell.cell_type == "code"
        for output in cell.outputs
    ), kind
