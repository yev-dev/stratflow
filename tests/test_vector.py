import numpy as np
import pandas as pd
import pytest

from stratflow.config import Settings
from stratflow.detectors.factory import create_detector
from stratflow.stores.numpy_store import NumpyVectorStore


@pytest.mark.parametrize("backend", ["numpy", "qdrant"])
def test_vector_scores_spike_and_retrieves_history(segments, backend):
    train, calibration, monitoring = segments
    detector = create_detector(Settings(detector="vector", vector_backend=backend,
                                       window_size=20, neighbors=3)).fit(train)
    scores = detector.score(monitoring, context=pd.concat([train, calibration]))
    assert len(scores) == len(monitoring)
    assert np.isfinite(scores).all()
    assert scores.iloc[55] > np.median(scores)
    neighbors = detector.similar_patterns(monitoring.index[55])
    assert len(neighbors) == 3
    assert all(n.metadata.get("end") for n in neighbors)


def test_detector_factory_accepts_custom_vector_store():
    custom = NumpyVectorStore()
    detector = create_detector(Settings(detector="vector"), store=custom)
    assert detector.store is custom

