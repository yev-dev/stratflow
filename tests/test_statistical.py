import numpy as np
import pandas as pd

from stratflow.detectors.statistical import RollingZScoreDetector


def test_rolling_zscore_flags_injected_spike(segments):
    train, calibration, monitoring = segments
    detector = RollingZScoreDetector(20).fit(train)
    scores = detector.score(monitoring, context=pd.concat([train, calibration]))
    assert len(scores) == len(monitoring)
    assert scores.iloc[55] > 6
    assert np.isfinite(scores).all()


def test_no_future_leakage_in_statistical_score(segments):
    train, _, monitoring = segments
    detector = RollingZScoreDetector(20).fit(train)
    first = detector.score(monitoring, context=train).iloc[0]
    modified = monitoring.copy()
    modified.iloc[-1] = 1_000_000
    assert detector.score(modified, context=train).iloc[0] == first

