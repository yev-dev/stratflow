import numpy as np
import pandas as pd
import pytest

from stratflow.detectors.ml import MLWindowDetector


@pytest.mark.parametrize("method", ["isolation_forest", "lof"])
def test_ml_detectors_rank_abnormal_window(segments, method):
    train, calibration, monitoring = segments
    detector = MLWindowDetector(window_size=20, algorithm=method).fit(train)
    scores = detector.score(monitoring, context=pd.concat([train, calibration]))
    assert len(scores) == len(monitoring)
    assert np.isfinite(scores).all()
    assert scores.iloc[55] > np.median(scores)

