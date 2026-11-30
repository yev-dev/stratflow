"""Feature extraction with RAG explicitly optional and no LLM requirements."""
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from stratflow.config import AppConfig
from .simulation import GapEpisode

ANOMALY_OPTIONS = ("none", "statistical", "ml", "vector", "rag", "proxy_rag")
FEATURE_NAMES = ("bias", "gap_length_div10", "volatility_pct", "last_return_pct",
                 "momentum_10d_pct", "last_return_z_div5", "detector_severity",
                 "detector_available")


@dataclass
class FeatureBuilder:
    config: AppConfig
    anomaly_method: str = "statistical"
    proxies: pd.DataFrame | None = None

    def __post_init__(self) -> None:
        if self.anomaly_method not in ANOMALY_OPTIONS:
            raise ValueError(f"Unknown anomaly feature method {self.anomaly_method!r}")
        if self.anomaly_method == "proxy_rag" and self.proxies is None:
            raise ValueError("proxy_rag features require aligned historical proxies")
        self._cache: dict[tuple[int, str], tuple[float, float]] = {}

    def _detector_features(self, pre: pd.Series) -> tuple[float, float]:
        if self.anomaly_method == "none":
            return 0.0, 0.0
        digest = int(pd.util.hash_pandas_object(pre, index=True).to_numpy(
            dtype="uint64").sum(dtype="uint64"))
        key = (self.anomaly_method, digest)
        if key in self._cache:
            return self._cache[key]
        series = pre if self.anomaly_method == "proxy_rag" else (
            np.log(pre).diff().dropna() if (pre > 0).all()
            else pre.diff().dropna())
        # Very short histories cannot calibrate the existing anomaly pipeline.
        window = min(self.config.anomaly.window_size, 12)
        if len(series) < max(100, window * 4):
            return 0.0, 0.0
        cfg = replace(self.config, anomaly=replace(
            self.config.anomaly, window_size=window,
            vector_backend="numpy", vector_embedding_mode="numeric",
        ))
        template = None
        proxy_prefix = None
        if self.anomaly_method == "proxy_rag":
            template = "equity_proxy_index" if self.proxies.shape[1] == 1 else "equity_proxy_basket"
            proxy_prefix = self.proxies.loc[pre.index]
            if proxy_prefix.isna().any().any():
                raise ValueError("Historical proxy data must be complete and aligned")
        if self.anomaly_method in {"statistical", "ml", "vector"}:
            # The same swappable estimator classes used by the existing pipeline,
            # without the LangGraph dependency for ordinary numerical analysis.
            # Fit only on earlier reference data; monitoring is the final 20 points.
            reference = series.iloc[:-20]
            monitoring = series.iloc[-20:]
            context = series.iloc[:-20]
            if self.anomaly_method == "statistical":
                from stratflow.detectors.statistical import RollingZScoreDetector
                detector = RollingZScoreDetector(window_size=window)
            elif self.anomaly_method == "ml":
                from stratflow.detectors.ml import MLWindowDetector
                detector = MLWindowDetector(window_size=window,
                                            algorithm=cfg.anomaly.ml_algorithm)
            else:
                from stratflow.detectors.vector import VectorSimilarityDetector
                from stratflow.stores.numpy_store import NumpyVectorStore
                detector = VectorSimilarityDetector(
                    store=NumpyVectorStore(), window_size=window,
                    neighbors=cfg.anomaly.neighbors)
            detector.fit(reference)
            history = detector.score(monitoring, context=context).dropna()
        else:
            # LangGraph historical RAG is an explicit opt-in; LLM is disabled.
            from stratflow.services.anomaly import create_anomaly_service
            result = create_anomaly_service(self.anomaly_method, cfg, template=template,
                                            llm_enabled=False).analyze(series,
                                                                       proxies=proxy_prefix)
            history = pd.to_numeric(result.data.get("score", pd.Series(dtype=float)),
                                    errors="coerce").dropna()
        if history.empty:
            value = (0.0, 0.0)
        else:
            score = float(history.iloc[-1])
            scale = max(float(history.std(ddof=0)), 1e-6)
            severity = float(np.clip((score - history.median()) / scale, -5, 5))
            value = (severity, 1.0)
        self._cache[key] = value
        return value

    def from_episode(self, episode: GapEpisode) -> np.ndarray:
        pre = episode.observed.iloc[:episode.start].dropna()
        if len(pre) < 30:
            raise ValueError("At least 30 earlier observations needed for RL state")
        if (pre > 0).all():
            r = np.log(pre).diff().dropna()
        else:
            r = pre.diff().dropna()
        tail = r.iloc[-30:]
        vol = float(tail.std(ddof=0))
        last = float(r.iloc[-1])
        z = float(np.clip((last - tail.mean()) / max(vol, 1e-8), -5., 5.))
        momentum = float((pre.iloc[-1] / pre.iloc[-11] - 1)
                         if (pre.iloc[-1] > 0 and pre.iloc[-11] > 0) else
                         pre.iloc[-1] - pre.iloc[-11])
        detector_severity, available = self._detector_features(pre)
        x = np.asarray([1., min(episode.gap_length / 10, 2),
                        min(vol * 100, 5.), np.clip(last * 100, -5, 5),
                        np.clip(momentum * 100, -10, 10), z / 5.,
                        detector_severity / 5., available], dtype=float)
        assert np.isfinite(x).all()
        return x
