"""Unsupervised drift metrics and supervised validation are separate."""

import numpy as np
import pandas as pd
import pytest

from stratflow.config import MonitoringSettings
from stratflow.monitoring import DriftMonitor, population_stability_index


def test_no_shift_has_near_zero_psi():
    rng = np.random.default_rng(4)
    x = rng.normal(size=600)
    assert population_stability_index(x, x) == pytest.approx(0, abs=1e-10)


def test_shift_is_detected_and_missingness_alerts():
    rng = np.random.default_rng(9)
    reference = pd.Series(rng.normal(size=500))
    current = pd.Series(rng.normal(loc=1.4, scale=1.3, size=500))
    current.iloc[::6] = np.nan
    report = DriftMonitor().evaluate(reference, current)
    assert report.metrics["psi"] > 0.2
    assert report.metrics["missing_rate_delta"] > 0.1
    assert report.requires_review


def test_label_metrics_need_reviewed_labels():
    rng = np.random.default_rng(4)
    samples = pd.Series(rng.normal(size=120))
    truth = np.array([True, False, True] + [False] * 117)
    alerts = np.array([True, True, False] + [False] * 117)
    report = DriftMonitor().evaluate(samples, samples.copy(),
                                     current_alerts=alerts, reviewed_labels=truth,
                                     reference_alert_rate=0.01)
    assert report.metrics["true_positives"] == 1
    assert report.metrics["false_positives"] == 1
    assert report.metrics["false_negatives"] == 1
    assert report.metrics["precision"] == 0.5
    assert report.metrics["recall"] == 0.5
    assert report.metrics["f1"] == 0.5


def test_embedding_shift_metric():
    rng = np.random.default_rng(3)
    reference = rng.normal(size=(100, 16))
    current = reference + 3.0
    values = pd.Series(rng.normal(size=100))
    report = DriftMonitor(MonitoringSettings()).evaluate(
        values, values.copy(),
        reference_embeddings=reference, current_embeddings=current,
    )
    assert report.metrics["embedding_centroid_shift"] > 0.5
    assert any("Embedding centroid" in warning for warning in report.warnings)


def test_monitor_rejects_short_samples_and_unaligned_labels():
    series = pd.Series(range(15), dtype=float)
    with pytest.raises(ValueError, match="finite"):
        DriftMonitor().evaluate(series, series)
    sample = pd.Series(np.arange(90, dtype=float))
    with pytest.raises(ValueError, match="align"):
        DriftMonitor().evaluate(sample, sample, current_alerts=np.zeros(2))
