"""Research monitoring metrics for market data and anomaly detectors.

PSI/KS check distribution shifts; neither proves a detector is wrong. KS
p-values assume independent samples and are only descriptive for correlated
financial observations. Label-based precision/recall require reviewed events.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from stratflow.config import MonitoringSettings


@dataclass(frozen=True)
class MonitoringReport:
    metrics: dict[str, Any]
    warnings: tuple[str, ...]

    @property
    def requires_review(self) -> bool:
        return bool(self.warnings)


def population_stability_index(reference: np.ndarray, current: np.ndarray,
                               bins: int = 10) -> float:
    """PSI with bin thresholds fixed solely from reference sample quantiles."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    if reference.ndim != 1 or current.ndim != 1:
        raise ValueError("PSI expects one-dimensional samples")
    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]
    if not len(reference) or not len(current):
        raise ValueError("PSI requires non-empty finite samples")
    if bins < 3:
        raise ValueError("At least three PSI bins required")
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) <= 2:
        # Degenerate constant reference: compare its exact mass with current.
        value = float(np.median(reference))
        edges = np.array([-np.inf, value - 1e-12, value + 1e-12, np.inf])
    else:
        edges = np.r_[-np.inf, edges[1:-1], np.inf]
    expected = np.histogram(reference, bins=edges)[0].astype(float)
    actual = np.histogram(current, bins=edges)[0].astype(float)
    # Add-one-style shrinkage prevents log(0) and keeps bins normalized.
    expected = (expected + 1e-4) / (expected.sum() + 1e-4 * len(expected))
    actual = (actual + 1e-4) / (actual.sum() + 1e-4 * len(actual))
    return float(np.sum((actual - expected) * np.log(actual / expected)))


class DriftMonitor:
    def __init__(self, settings: MonitoringSettings | None = None):
        self.settings = settings or MonitoringSettings()

    def evaluate(
        self, reference: pd.Series, current: pd.Series,
        *, current_alerts: np.ndarray | None = None,
        reference_alert_rate: float | None = None,
        reviewed_labels: np.ndarray | None = None,
        reference_embeddings: np.ndarray | None = None,
        current_embeddings: np.ndarray | None = None,
    ) -> MonitoringReport:
        """Compare reference/current data; optionally assess labelled alert quality."""
        if not isinstance(reference, pd.Series) or not isinstance(current, pd.Series):
            raise TypeError("Monitoring expects pandas Series")
        ref = pd.to_numeric(reference, errors="raise").to_numpy(dtype=float)
        now = pd.to_numeric(current, errors="raise").to_numpy(dtype=float)
        if np.isinf(ref).any() or np.isinf(now).any():
            raise ValueError("Infinite observations are invalid")
        ref_valid, now_valid = ref[np.isfinite(ref)], now[np.isfinite(now)]
        if min(len(ref_valid), len(now_valid)) < self.settings.min_observations:
            raise ValueError(f"Need {self.settings.min_observations} finite values per sample")

        psi = population_stability_index(ref_valid, now_valid, self.settings.psi_bins)
        ks = ks_2samp(ref_valid, now_valid, alternative="two-sided", method="auto")
        missing_difference = float(np.isnan(now).mean() - np.isnan(ref).mean())
        metrics: dict[str, Any] = {
            "reference_count": len(ref_valid), "current_count": len(now_valid),
            "reference_mean": float(ref_valid.mean()), "current_mean": float(now_valid.mean()),
            "reference_std": float(ref_valid.std(ddof=1)),
            "current_std": float(now_valid.std(ddof=1)),
            "psi": psi, "ks_statistic": float(ks.statistic),
            "ks_pvalue_descriptive": float(ks.pvalue),
            "reference_missing_rate": float(np.isnan(ref).mean()),
            "current_missing_rate": float(np.isnan(now).mean()),
            "missing_rate_delta": missing_difference,
        }
        warnings: list[str] = []
        if psi > self.settings.psi_warning:
            warnings.append("Input distribution changed: PSI exceeds research threshold")
        if float(ks.pvalue) < self.settings.ks_alpha:
            warnings.append("KS diagnostic reports a distribution shift; check serial dependence")
        if missing_difference > self.settings.missing_rate_delta_warning:
            warnings.append("Missing observation rate increased")

        if current_alerts is not None:
            predicted = np.asarray(current_alerts, dtype=bool)
            if predicted.shape != (len(now),):
                raise ValueError("Alerts must align to current observations")
            alert_rate = float(predicted.mean())
            metrics["current_alert_rate"] = alert_rate
            if reference_alert_rate is not None:
                if not 0 <= reference_alert_rate <= 1:
                    raise ValueError("Reference alert rate must be between zero and one")
                ratio = (alert_rate / reference_alert_rate
                         if reference_alert_rate > 0 else None)
                metrics["alert_rate_ratio"] = ratio
                if ratio is not None and ratio > self.settings.anomaly_rate_ratio_warning:
                    warnings.append("Anomaly alert frequency exceeded historical expectation")
            if reviewed_labels is not None:
                truth = np.asarray(reviewed_labels, dtype=bool)
                if truth.shape != predicted.shape:
                    raise ValueError("Reviewed labels must align to current alerts")
                tp = int((predicted & truth).sum())
                fp = int((predicted & ~truth).sum())
                fn = int((~predicted & truth).sum())
                tn = int((~predicted & ~truth).sum())
                precision = tp / (tp + fp) if tp + fp else 0.0
                recall = tp / (tp + fn) if tp + fn else 0.0
                metrics.update({
                    "true_positives": tp, "false_positives": fp,
                    "false_negatives": fn, "true_negatives": tn,
                    "precision": precision, "recall": recall,
                    "f1": 2 * precision * recall / (precision + recall)
                    if precision + recall else 0.0,
                    "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
                })
        elif reviewed_labels is not None:
            raise ValueError("Reviewed labels require current_alerts")

        if reference_embeddings is not None or current_embeddings is not None:
            if reference_embeddings is None or current_embeddings is None:
                raise ValueError("Provide both embedding sets")
            original = np.asarray(reference_embeddings, dtype=float)
            latest = np.asarray(current_embeddings, dtype=float)
            if original.ndim != 2 or latest.ndim != 2 or original.shape[1] != latest.shape[1]:
                raise ValueError("Embedding dimensions differ")
            if not np.isfinite(original).all() or not np.isfinite(latest).all():
                raise ValueError("Non-finite embeddings")
            centroid = original.mean(axis=0)
            baseline_spread = max(float(np.mean(np.linalg.norm(original - centroid, axis=1))),
                                  1e-12)
            shift = float(np.linalg.norm(latest.mean(axis=0) - centroid) / baseline_spread)
            metrics["embedding_centroid_shift"] = shift
            if shift > self.settings.embedding_centroid_shift_warning:
                warnings.append("Embedding centroid moved relative to reference spread")

        return MonitoringReport(metrics=metrics, warnings=tuple(warnings))
