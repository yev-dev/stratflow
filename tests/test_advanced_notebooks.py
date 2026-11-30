"""Embedding and drift studies have reproducible explanations and code."""

from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]


def test_embedding_notebook_contains_interactive_and_static_visualization():
    notebook = nbformat.read(ROOT / "notebooks/12_embedding_anomaly_3d.ipynb",
                             as_version=4)
    nbformat.validate(notebook)
    source = "\n".join(cell.source for cell in notebook.cells)
    assert "plot_embedding_3d" in source
    assert "project_embeddings_3d" in source
    assert "PCA" in source
    assert "projection=" in source
    assert "sns.scatterplot" in source


def test_monitoring_notebook_discloses_drift_limitations_and_validation():
    notebook = nbformat.read(ROOT / "notebooks/13_monitoring_validation.ipynb",
                             as_version=4)
    nbformat.validate(notebook)
    source = "\n".join(cell.source for cell in notebook.cells)
    for term in ("PSI", "KS", "precision", "recall", "DriftMonitor", "walk-forward",
                 "embedding", "lookahead"):
        assert term.lower() in source.lower()
    assert "sns.lineplot" in source
