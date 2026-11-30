"""PCA projection of embedding search, with data-leakage-safe fitting.

Visual distances are approximate: the detector scores neighbors in the ORIGINAL
high-dimensional space. PCA is trained solely on historical reference windows,
then applied to monitoring windows without updating its axes.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA


@dataclass(frozen=True)
class EmbeddingProjection3D:
    reference: np.ndarray
    monitoring: np.ndarray
    flags: np.ndarray
    dates: tuple[str, ...]
    explained_variance: tuple[float, float, float]
    neighbors: np.ndarray  # monitoring x K historical reference indices (original space)
    neighbor_distances: np.ndarray

    @property
    def explained_variance_total(self) -> float:
        return float(sum(self.explained_variance))


def project_embeddings_3d(
    reference: np.ndarray, monitoring: np.ndarray,
    flags: np.ndarray, dates: list[str] | tuple[str, ...], *, neighbors: int = 3,
) -> EmbeddingProjection3D:
    """Fit reference-only PCA and retain real-space nearest neighbours."""
    train = np.asarray(reference, dtype=float)
    current = np.asarray(monitoring, dtype=float)
    flags = np.asarray(flags, dtype=bool)
    if train.ndim != 2 or current.ndim != 2 or train.shape[1] != current.shape[1]:
        raise ValueError("Reference/monitoring embedding dimensions must agree")
    if min(*train.shape) < 3 or current.shape[0] < 1:
        raise ValueError("Need at least three samples and three vector dimensions")
    if len(flags) != len(current) or len(dates) != len(current):
        raise ValueError("Monitoring flags, dates and embeddings must be aligned")
    if not np.isfinite(train).all() or not np.isfinite(current).all():
        raise ValueError("Embedding projections require finite vectors")
    if neighbors < 1:
        raise ValueError("neighbors must be positive")

    pca = PCA(n_components=3, random_state=42)
    historical = pca.fit_transform(train)
    live = pca.transform(current)
    # The actual detector uses these high-dimensional Euclidean distances.
    distances = np.linalg.norm(current[:, None, :] - train[None, :, :], axis=2)
    nearest = np.argsort(distances, axis=1)[:, :min(neighbors, len(train))]
    actual_distances = np.take_along_axis(distances, nearest, axis=1)
    return EmbeddingProjection3D(
        reference=historical, monitoring=live, flags=flags,
        dates=tuple(str(value) for value in dates),
        explained_variance=tuple(float(x) for x in pca.explained_variance_ratio_),
        neighbors=nearest, neighbor_distances=actual_distances,
    )


def plot_embedding_3d(projection: EmbeddingProjection3D, *, selected: int = 0):
    """Return an interactive Plotly 3D view with true nearest-neighbor links."""
    import plotly.graph_objects as go

    if not 0 <= selected < len(projection.monitoring):
        raise IndexError("Selected monitoring observation does not exist")
    fig = go.Figure()
    reference = projection.reference
    fig.add_trace(go.Scatter3d(
        x=reference[:, 0], y=reference[:, 1], z=reference[:, 2],
        mode="markers", name="Historical reference", marker={"size": 3, "color": "#64748b",
                                                     "opacity": 0.30},
        hovertemplate="Historical window<extra></extra>",
    ))
    monitoring = projection.monitoring
    for flag, label, color in [(False, "Normal monitoring", "#0d9488"),
                               (True, "Flagged monitoring", "#dc2626")]:
        mask = projection.flags == flag
        if mask.any():
            fig.add_trace(go.Scatter3d(
                x=monitoring[mask, 0], y=monitoring[mask, 1], z=monitoring[mask, 2],
                mode="markers", name=label,
                marker={"size": 5, "color": color, "opacity": 0.85},
                text=np.asarray(projection.dates)[mask],
                hovertemplate="Date %{text}<extra></extra>",
            ))
    point = monitoring[selected]
    fig.add_trace(go.Scatter3d(
        x=[point[0]], y=[point[1]], z=[point[2]], name="Selected window",
        mode="markers", marker={"size": 11, "symbol": "diamond", "color": "#f59e0b"},
        text=[projection.dates[selected]], hovertemplate="Selected %{text}<extra></extra>",
    ))
    for rank, (ref_id, distance) in enumerate(zip(
        projection.neighbors[selected], projection.neighbor_distances[selected],
    ), start=1):
        neighbor = reference[int(ref_id)]
        fig.add_trace(go.Scatter3d(
            x=[point[0], neighbor[0]], y=[point[1], neighbor[1]],
            z=[point[2], neighbor[2]], mode="lines",
            name=f"Neighbor {rank} (true distance {distance:.3g})",
            line={"width": 4, "color": "#f59e0b"},
            hoverinfo="name",
        ))
    fig.update_layout(
        height=600, margin={"l": 0, "r": 0, "b": 0, "t": 45},
        title="Embedding windows projected into three principal components",
        scene={"xaxis_title": "PC 1", "yaxis_title": "PC 2", "zaxis_title": "PC 3"},
        legend={"orientation": "h", "y": -0.15},
    )
    return fig
