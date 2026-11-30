"""PCA projection must not change detector scores or use future training data."""

import numpy as np
import pytest

from stratflow.visualization import plot_embedding_3d, project_embeddings_3d


def test_training_only_projection_and_real_distances():
    rng = np.random.default_rng(17)
    reference = rng.normal(size=(100, 8))
    live = rng.normal(size=(15, 8))
    flags = np.array([False] * 14 + [True])
    dates = [f"day-{i}" for i in range(15)]
    view = project_embeddings_3d(reference, live, flags, dates, neighbors=3)
    assert view.reference.shape == (100, 3)
    assert view.monitoring.shape == (15, 3)
    assert view.flags[-1]
    assert 0 < view.explained_variance_total <= 1
    true_distances = np.linalg.norm(reference - live[-1], axis=1)
    assert view.neighbors[-1, 0] == int(np.argmin(true_distances))
    assert view.neighbor_distances[-1, 0] == pytest.approx(min(true_distances))
    # Updating future values must never change the fit on reference history.
    other = project_embeddings_3d(reference, live + 100, flags, dates)
    np.testing.assert_allclose(view.reference, other.reference)


def test_3d_plot_is_interactive():
    rng = np.random.default_rng(7)
    sample = project_embeddings_3d(
        rng.normal(size=(40, 6)), rng.normal(size=(12, 6)),
        np.zeros(12, dtype=bool), [f"day{i}" for i in range(12)],
    )
    plot = plot_embedding_3d(sample, selected=3)
    assert len(plot.data) >= 4
    assert plot.data[0].type == "scatter3d"
    assert "PC 1" == plot.layout.scene.xaxis.title.text


def test_projection_rejects_mismatched_dimensions():
    with pytest.raises(ValueError, match="dimensions"):
        project_embeddings_3d(
            np.ones((15, 6)), np.ones((5, 7)), np.zeros(5, dtype=bool), list(range(5)),
        )
