"""Rebuild 3D embedding methodology and live monitoring validation notebooks."""

import hashlib
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]


def md(text: str) -> dict:
    return {"cell_type": "markdown", "id": hashlib.sha256(("md:" + text).encode()).hexdigest()[:8], "metadata": {},
            "source": dedent(text).strip().splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "id": hashlib.sha256(("code:" + text).encode()).hexdigest()[:8], "metadata": {},
            "source": dedent(text).strip().splitlines(keepends=True),
            "execution_count": None, "outputs": []}


def write(filename: str, cells: list[dict]) -> None:
    result = {"cells": cells, "metadata": {"kernelspec": {
        "display_name": "Python 3", "language": "python", "name": "python3",
    }, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    path = ROOT / "notebooks" / filename
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(path.relative_to(ROOT))


def embedding_notebook() -> list[dict]:
    return [
        md("""
        # Embedding anomaly detection in three dimensions

        **Objective:** understand how sliding time-series windows become
        vectors, why nearest-neighbour distance can detect unusual FX market
        behaviour, and what a three-dimensional PCA picture can and cannot show.

        We use reproducible simulated FX prices and the same code paths as the
        LangGraph vector detector. **No model credentials are necessary** for
        the default numeric-window experiment.
        """),
        md("""
        ## 1. Method assumptions and representation

        A time series is split into overlapping windows of width W=30. Window
        vectors are robustly scaled using historical training data, with no
        refit on the calibration or monitoring segments. We assume similar
        recent return patterns should often have nearby historical neighbours.

        The detector score is the mean Euclidean distance to the k=5 closest
        historical windows **in the original W-dimensional vector space**.
        Thresholds are calibrated on the next chronological segment, then
        applied to a future monitoring segment.

        Limitations: seasonality, volatility regimes, changing quote quality,
        overlapping samples and market holidays can change nearest-neighbour
        behaviour without data errors. Distance is a ranking signal, not a
        probability of fraud or pricing error.
        """),
        code("""
        import numpy as np
        import pandas as pd
        import seaborn as sns
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D

        from stratflow.detectors.vector import VectorSimilarityDetector
        from stratflow.market_scenarios import generate_market_case
        from stratflow.stores.numpy_store import NumpyVectorStore
        from stratflow.visualization import plot_embedding_3d, project_embeddings_3d

        sns.set_theme(style="whitegrid")
        scenario = generate_market_case("fx_spot", n=500, seed=29)
        values = scenario.observations
        train, calibrate, monitor = values.iloc[:300], values.iloc[300:400], values.iloc[400:]
        detector = VectorSimilarityDetector(NumpyVectorStore(), window_size=30, neighbors=5)
        detector.fit(train)
        calibration_scores = detector.score(calibrate, context=train)
        threshold = float(np.quantile(calibration_scores, 0.98))
        scores = detector.score(monitor, context=pd.concat([train, calibrate]))
        flags = scores > threshold
        print("Reference vectors", detector.reference_vectors.shape)
        print("Monitoring vectors", detector.monitoring_vectors.shape)
        print("Anomaly threshold", round(threshold, 4), "flagged", int(flags.sum()))
        """),
        md("""
        ## 2. Projection from many dimensions into three

        PCA learns an orthogonal coordinate system from the *reference* vector
        matrix only. The three principal components capture the largest
        historical variation and provide a rotation-friendly visual.

        For new observations, apply the **unchanged** projection matrix.
        Note that the plot compresses information: two windows that look close
        on these axes may be far apart in the omitted dimensions. The detector
        continues to score the original full-dimensional vectors.
        """),
        code("""
        view = project_embeddings_3d(
            detector.reference_vectors, detector.monitoring_vectors,
            flags.to_numpy(), [dt.isoformat() for dt in monitor.index], neighbors=5,
        )
        selected = (int(np.flatnonzero(flags.to_numpy())[0]) if flags.any()
                    else int(np.argmax(scores.to_numpy())))
        print("Variance captured by 3D PCA", round(view.explained_variance_total, 3))
        interactive_figure = plot_embedding_3d(view, selected=selected)
        interactive_figure.show()  # rotate, zoom, inspect real kNN distances
        """),
        md("""
        ## 3. Static scientific plots for Word and PDF exports

        The interactive Plotly scene is designed for Streamlit/Jupyter. The
        following Matplotlib 3D and Seaborn views are deliberately regenerated
        from exactly the same embeddings whenever a consolidated document is
        created with `--execute`.
        """),
        code("""
        fig = plt.figure(figsize=(10, 6))
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(*view.reference.T, s=8, color="#64748b", alpha=0.25,
                   label="Historical")
        ax.scatter(*view.monitoring[~view.flags].T, s=24,
                   color="#0d9488", alpha=0.8, label="Normal")
        if view.flags.any():
            ax.scatter(*view.monitoring[view.flags].T, s=48, color="#dc2626",
                       label="Flagged")
        ax.scatter(*view.monitoring[selected], s=90, color="#f59e0b", marker="D")
        for ref_id in view.neighbors[selected]:
            segment = np.stack([view.monitoring[selected], view.reference[ref_id]])
            ax.plot(*segment.T, color="#f59e0b", alpha=0.8)
        ax.set(xlabel="PC1", ylabel="PC2", zlabel="PC3",
               title="Financial return windows in three PCA dimensions")
        ax.legend(loc="upper left")
        plt.tight_layout()
        plt.show()
        """),
        code("""
        frame = pd.DataFrame({"PC1": view.monitoring[:, 0],
                              "PC2": view.monitoring[:, 1],
                              "Status": np.where(view.flags, "Flagged", "Normal")})
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.scatterplot(data=frame, x="PC1", y="PC2", hue="Status", ax=ax,
                        palette={"Normal": "#0d9488", "Flagged": "#dc2626"})
        ax.set_title("The same points in two dimensions (further information loss)")
        plt.tight_layout()
        plt.show()
        """),
        md("""
        ## 4. Validation of embedding similarity

        We verify time ordering, no training on monitoring observations,
        vector dimensional stability, and agreement of full-space Euclidean
        distances with the neighbour list. Measuring the fraction of variance
        shown in 3D prevents over-interpreting the plot. Labels from manually
        confirmed market-data errors are ultimately needed to evaluate alert
        precision, recall and detection delays.
        """),
        code("""
        idx = selected
        actual = np.linalg.norm(detector.reference_vectors - detector.monitoring_vectors[idx],
                                axis=1)
        assert int(np.argmin(actual)) == int(view.neighbors[idx][0])
        assert np.isclose(actual[view.neighbors[idx][0]], view.neighbor_distances[idx][0])
        print("Nearest real vector distance", round(float(actual.min()), 4))
        print("3D explained variance", round(view.explained_variance_total, 3))
        print("First monitored observation", monitor.index[0])
        """),
        md("""
        ## 5. LiteLLM text embeddings as an experimental alternative

        Set `--embedding-mode litellm --embedding-model ollama/nomic-embed-text`
        in the CLI/dashboard to encode formatted numeric windows through
        `LiteLLMEmbeddingClient`. Unlike the built-in numeric encoder, a text
        model is **not trained specifically for scale-sensitive market returns**.
        Benchmark detection quality, drift, cost, latency, and model versions
        before using it outside exploratory research. This notebook stays
        offline by default to remain reproducible.

        **Production monitoring:** compare current/reference embedding
        centroid and spread, score distributions, alert rates, held-out labelled
        events, missingness and reference-age sensitivity. See notebook 13.
        """),
    ]


def monitoring_notebook() -> list[dict]:
    return [
        md("""
        # Ongoing performance monitoring and model validation

        **Objective:** monitor whether anomaly and gap-filling methods continue
        to behave as assumed when financial data moves into new regimes. Drift
        diagnostics detect change in inputs; independently reviewed anomaly
        labels measure whether alerts remain useful.

        Simulated examples use reproducible market data with an explicit regime
        shift. Operational alert thresholds are **research defaults** and should
        be calibrated separately for each instrument and sampling frequency.
        """),
        md("""
        ## 1. Assumptions and validation boundaries

        - Match units, transformations, market-hours, holidays and quote sources
          across reference and monitoring periods.
        - Use chronological holdouts and walk-forward testing; prevent
          lookahead leakage. Never train imputation or PCA on future samples
          when assessing live performance.
        - Use reference-period quantiles to form fixed PSI bins. A high PSI
          means a distribution changed, not that a detected outlier is wrong.
        - KS p-values assume independent samples. Autocorrelation and
          overlapping market windows invalidate naive significance claims.
        - Alert precision/recall require reviewed error labels and a defined
          tolerance window; delayed/partial labels create selection bias.
        - Gap filling should be compared on a known synthetic mask plus
          independent real-world quote reconciliation, not merely smoothness.
        """),
        code("""
        import numpy as np
        import pandas as pd
        import seaborn as sns
        import matplotlib.pyplot as plt

        from stratflow.config import MonitoringSettings
        from stratflow.monitoring import DriftMonitor

        rng = np.random.default_rng(207)
        dates = pd.bdate_range("2024-01-01", periods=800, tz="UTC")
        returns = pd.Series(np.r_[rng.normal(0, 0.006, 500),
                                  rng.normal(0.004, 0.018, 300)], index=dates)
        reference = returns.iloc[:400]
        calm = returns.iloc[400:500]
        stressed = returns.iloc[500:]
        with_missing = stressed.copy()
        with_missing.iloc[::9] = np.nan
        monitor = DriftMonitor(MonitoringSettings(min_observations=50))
        base = monitor.evaluate(reference, calm)
        changed = monitor.evaluate(reference, with_missing)
        print("Calm PSI", round(base.metrics["psi"], 3),
              "Stressed PSI", round(changed.metrics["psi"], 3))
        print("Review warnings:", *changed.warnings, sep=" | ")
        """),
        md("""
        ## 2. Input distribution and data-quality monitoring

        Track reference/current mean, standard deviation, PSI, KS descriptive
        statistic, and fraction of missing observations. Verify the alerting
        threshold on past known regime transitions to establish instrument-
        specific false-alarm rates. Escalate missing-data incidents to the
        market-data source rather than concealing them with imputation.
        """),
        code("""
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        sns.kdeplot(reference, label="Reference", ax=axes[0], color="#0d9488")
        sns.kdeplot(stressed, label="New regime", ax=axes[0], color="#dc2626")
        axes[0].set(title="Return distribution shift", xlabel="Daily return")
        axes[0].legend()
        rolling = returns.rolling(30).std()
        sns.lineplot(x=rolling.index, y=rolling.to_numpy(), ax=axes[1], color="#2563eb")
        axes[1].axvline(dates[500], ls="--", color="#dc2626", label="Regime change")
        axes[1].set(title="Rolling realized volatility", ylabel="30-day volatility")
        axes[1].legend()
        plt.tight_layout()
        plt.show()
        """),
        md("""
        ## 3. Monitor anomaly alert quality with reviewed labels

        The model's alert rate can drift for valid economic reasons, so compare
        it with labelled event outcomes. Precision measures the fraction of
        alerts confirmed as anomalies; recall measures the fraction of known
        anomalies detected. F1 summarizes both. Report false-positive rate and
        detection latency separately, and review false-negative examples.

        The example below uses *synthetic ground-truth* error labels.
        """),
        code("""
        synthetic_labels = np.zeros(len(stressed), dtype=bool)
        synthetic_labels[[20, 60, 140, 290]] = True
        test_alerts = np.zeros(len(stressed), dtype=bool)
        test_alerts[[20, 23, 60, 180, 290]] = True
        review = monitor.evaluate(reference, stressed,
                                  current_alerts=test_alerts,
                                  reference_alert_rate=0.015,
                                  reviewed_labels=synthetic_labels)
        print({k: round(review.metrics[k], 3) for k in
               ["precision", "recall", "f1", "false_positive_rate",
                "current_alert_rate"]})
        """),
        md("""
        ## 4. Vector embedding drift

        Use the *same embedding model version* and window normalisation for
        both periods. Centroid displacement relative to historical within-
        sample spread flags embedding movement. A centroid can remain stable
        while tails and clusters change, so also inspect distance distributions,
        cluster composition, kNN instability and data coverage. Embedding
        projection axes must be fitted on reference data only.
        """),
        code("""
        ref_embeddings = rng.normal(size=(250, 32))
        new_embeddings = rng.normal(size=(150, 32)) + 1.7
        drift = monitor.evaluate(reference, stressed,
                                 reference_embeddings=ref_embeddings,
                                 current_embeddings=new_embeddings)
        print("Normalized centroid shift", round(drift.metrics["embedding_centroid_shift"], 3))
        """),
        md("""
        ## 5. Walk-forward stability and monitoring cadence

        Slide a fixed monitoring window over later samples while retaining
        baseline PSI bins, and plot the metric through the regime transition.
        For a real deployment, freeze validated models and thresholds between
        approved refreshes, log every release, and store monitoring outcomes
        alongside input snapshot hashes, model/embedding version, detector
        parameters, and review decisions.
        """),
        code("""
        windows = []
        for end in range(460, len(returns) + 1, 20):
            chunk = returns.iloc[end-60:end]
            assessed = monitor.evaluate(reference, chunk)
            windows.append({"date": returns.index[end-1], "PSI": assessed.metrics["psi"],
                            "KS": assessed.metrics["ks_statistic"]})
        history = pd.DataFrame(windows)
        fig, ax = plt.subplots(figsize=(11, 4))
        sns.lineplot(data=history, x="date", y="PSI", marker="o", ax=ax)
        ax.axhline(monitor.settings.psi_warning, ls="--", color="#dc2626",
                   label="Illustrative review threshold")
        ax.set(title="Walk-forward population stability index", ylabel="PSI")
        ax.legend()
        plt.tight_layout()
        plt.show()
        """),
        md("""
        ## 6. Validation and review checklist

        1. **Data controls:** missing/duplicate ticks, timestamps, unit changes,
           out-of-order updates, calendar gaps, source lineage, stale feeds.
        2. **Method assumptions:** market regime and stationarity of transformed
           factors, feature leakage, vector window overlap and scaling.
        3. **Statistical validation:** chronological and stressed holdouts,
           bootstrap confidence intervals (prefer block resampling), seeded
           bad ticks, latency, model sensitivity and uncertainty.
        4. **Outcome validation:** analyst-reviewed labels, event-level precision,
           recall, false positives, false negatives and alert fatigue.
        5. **Governance:** record model version, library dependencies, inputs,
           training/reference period, configuration, review owner and action;
           establish escalation and rollback criteria.

        **Limitations:** PSI thresholds are heuristic; KS on dependent samples
        requires appropriate adjustments. Covariate drift alone does not prove
        concept drift or reduced alert precision. Synthetic labels are useful
        for unit tests but cannot replace independent market-data validation.
        """),
    ]


def main() -> None:
    write("12_embedding_anomaly_3d.ipynb", embedding_notebook())
    write("13_monitoring_validation.ipynb", monitoring_notebook())


if __name__ == "__main__":
    main()
