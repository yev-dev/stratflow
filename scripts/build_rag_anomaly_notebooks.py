"""Rebuild the two Anomaly RAG methodology and model validation notebooks.

The Markdown is the authoritative report source, and the code regenerates all
figures during notebook execution. Run report generation to refresh Word/PDF.
"""

from pathlib import Path
from textwrap import dedent

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks"


def markdown(text: str):
    return nbf.v4.new_markdown_cell(dedent(text).strip())


def code(text: str):
    return nbf.v4.new_code_cell(dedent(text).strip())


def write_notebook(filename: str, cells: list) -> None:
    nb = nbf.v4.new_notebook(cells=cells,
                            metadata={"kernelspec": {"name": "python3",
                                                     "display_name": "Python 3",
                                                     "language": "python"}})
    nbf.write(nb, OUTPUT / filename)


def main() -> None:
    write_notebook("14_anomaly_rag_instruction_templates.ipynb", [
        markdown("""
        # Anomaly Detection RAG: Instruction Templates and Retrieval

        **Objective:** compare an incoming target subsequence with a fixed
        reference archive of historical subsequences, then investigate
        calibrated novelty and retrieve historical analogues.

        This notebook documents the reference method in `stratflow.anomaly_rag`,
        not a claim that the classifier identifies real trading errors.

        **Data:** seeded 1,200 hourly observations with 24-hour and 168-hour
        seasonality and three synthetic shocks held out in the monitoring slice.
        The data is illustrative, not exchange/vendor data.

        ## Algorithm and assumptions

        1. Sort timestamps and reject NaN, infinity and duplicate timestamps.
        2. Divide observations chronologically into training (60%), calibration
           (20%), and monitoring (20%). Never include target windows in the
           historical retrieval index.
        3. Fit a robust median/MAD scale on training observations *only*.
        4. Embed fixed-width training subsequences. `contextual` uses all
           normalized coordinates; `point` uses latest value and recent
           difference; `collective` uses mean, dispersion, change and jump.
        5. Store reference vectors via a factory (NumPy exact or Qdrant).
        6. Query the top-k nearest historical vectors (Euclidean distance).
           Convert distances into a mean novelty score using normalized
           temporal weights; normalize by square-root vector dimension.
        7. Calibrate novelty on the strictly later calibration period, then
           assess *only* the still-later monitoring period.

        The temporal weighting half-life measures **elapsed hours**, not
        position in an array. Hourly cadence is a *data assumption* to check.

        ## Parameter grammar

        ```text
        [ANOMALY_DETECTION_PARAMETERS]
        - window_size: 168
        - metric_type: contextual
        - z_score_threshold: 3.0
        - top_k_similar_windows: 4
        - temporal_weighting: exponential_decay(half_life=24h)
        - instruction: Compare incoming subsequences with the retrieved examples.
        ```

        Parameter syntax is validated; the instruction line changes optional
        **LLM explanation only**, never numerical scores or thresholds.
        """),
        code("""
        import json
        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        import seaborn as sns
        from stratflow.anomaly_rag import (load_instruction_library, parse_instruction_block,
                                        format_instruction_block, create_anomaly_rag_processor)
        from stratflow.anomaly_rag.datasets import hourly_contextual_sample
        from stratflow.config import load_app_config

        config = load_app_config(profile="dev")
        series, known_anomalies = hourly_contextual_sample()
        template = load_instruction_library()["hourly_contextual"]
        params = parse_instruction_block(format_instruction_block(template.parameters))
        print(format_instruction_block(params))
        print("Samples", len(series), "Injected positions", known_anomalies)
        """),
        markdown("""
        ## Simulated hourly input and injected ground truth

        Anomaly labels are withheld from reference building and calibration.
        Their only allowed use is *post-hoc* validation on monitoring timestamps.
        A true market jump and a bad quote can look identical in a univariate
        vector; this method cannot diagnose which one occurred.
        """),
        code("""
        fig, ax = plt.subplots(figsize=(12, 3.5))
        sns.lineplot(x=series.index, y=series.values, ax=ax, label="Hourly observations")
        ax.scatter(known_anomalies, series.reindex(known_anomalies), color="crimson",
                   s=55, zorder=3, label="Injected shocks")
        ax.set(title="Synthetic context and known shocks", ylabel="Hourly change")
        ax.legend()
        plt.show()
        """),
        markdown("""
        ## Calibrated novelty, not an arbitrary raw Euclidean threshold

        Given a query vector \\(x_t\\) and historical neighbors \\(r_i\\),
        obtain distances \\(d_i=\\|x_t-r_i\\|_2\\). For a half-life \\(H\\)
        in *hours* and age \\(a_i\\), define normalized weights:

        \\[ w_i = \\frac{2^{-a_i/H}}{\\sum_j 2^{-a_j/H}} \\]

        The novelty score is \\(s_t=\\sum_i w_i d_i/\\sqrt{D}\\), where
        \\(D\\) is the vector dimension. Set calibration median \\(m\\) and
        robust scale \\(s=\\max(1.4826\\,\\mathrm{MAD},0.1\\sigma,10^{-9})\\),
        then alert when \\(z_t=(s_t-m)/s\\) exceeds `z_score_threshold`.

        A 3.0 novelty score is **not** a guaranteed three-standard-deviation
        Gaussian false-positive criterion. Estimate empirical false alerts on
        reviewed, unseen data; nearby windows are dependent observations.
        """),
        code("""
        result = create_anomaly_rag_processor(config).run(
            series, params, template=template.name, known_labels=list(known_anomalies)
        )
        print(json.dumps(result.summary, indent=2))
        print("Validation fields", sorted(result.validation))
        print("Retrieved analogues", len(result.retrieved))
        """),
        code("""
        fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
        sns.lineplot(x=result.scores.index, y=result.scores['value'], ax=axes[0])
        hits = result.scores[result.scores['is_anomaly']]
        axes[0].scatter(hits.index, hits['value'], color='crimson', label='Flagged')
        sns.lineplot(x=result.scores.index, y=result.scores['z_score'], ax=axes[1])
        axes[1].axhline(params.z_score_threshold, linestyle='--', color='crimson',
                        label='Configured calibrated threshold')
        axes[0].set_ylabel('Value')
        axes[1].set_ylabel('Novelty z')
        for ax in axes: ax.legend()
        plt.show()
        """),
        markdown("""
        ## Retrieval evidence and human review

        Returned neighbors carry source timestamps, original Euclidean
        distances and temporal weights. They are **not** proof of the same
        underlying event or error. Review market calendars, quotes, exchange
        venues, corporate actions and instrument-specific conventions.

        Compare the `temporal_weighting=none` baseline to the exponential
        weighting experiment before selecting a research default. A 24h
        half-life can suppress older but genuinely comparable analogues.
        """),
        code("""
        analogues = pd.DataFrame([item.__dict__ for item in result.retrieved])
        display(analogues.head(12))
        print(result.explanation)
        """),
        markdown("""
        ## Key limitations and validation contract

        - **Data preparation:** compare transformed stationary changes rather
          than blindly indexing raw prices with a secular trend.
        - **Sampling:** a fixed 168-point window represents one week *only* if
          the input has complete hourly observations. Check calendars and gaps.
        - **Reference drift:** the historical index is frozen per run. True
          regime changes can create many alerts until independently reviewed.
        - **Parameter choice:** window, metric, k, half-life and z threshold
          must be fixed before using the holdout for performance selection.
        - **Review:** use human-labeled events and track precision, recall,
          alert rate, latency, PSI/KS drift, and embedding centroid shift.
        - **Explainability:** dimensionality reduction is for visualization
          only. Decisions are made using original feature vectors.
        - **LLM:** free-text prompts affect commentary only; a hosted LLM
          may receive summary statistics and retrieved-window metadata.

        **Operational gate:** investigate alerts and observed drift before
        accepting the method for production market-data controls.
        """),
    ])

    write_notebook("15_anomaly_rag_drift_validation.ipynb", [
        markdown("""
        # Ongoing performance monitoring for Anomaly Detection RAG

        This notebook produces **repeatable validation evidence** from the
        same `AnomalyRAGProcessor` used by `stratflow_batch` and Streamlit.

        It compares three experiments:

        1. Base data and fixed threshold.
        2. Distribution shift introduced *only* into the monitoring period.
        3. No temporal weighting against an exponentially weighted baseline.

        This is a **research experiment**, not an unbiased production backtest.
        Running multiple templates on the same holdout and choosing the best
        result overfits that holdout; obtain a fresh test period afterwards.

        ## Assumptions and statistical significance

        - Reference/calibration/monitoring are strictly chronological.
        - Overlapping windows are strongly dependent. KS p-values are *only
          diagnostic*, not valid iid hypothesis-test guarantees.
        - PSI is measured using bins derived from the reference period.
        - Calibration novelty uses a robust median/MAD scale; z is not
          necessarily Gaussian. Alert thresholds need historical review.
        - Synthetic shock labels are incomplete approximations of reality:
          high accuracy on fake bad ticks is no guarantee of live performance.
        """),
        code("""
        from dataclasses import replace
        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        import seaborn as sns
        from stratflow.anomaly_rag import load_instruction_library, create_anomaly_rag_processor
        from stratflow.anomaly_rag.datasets import hourly_contextual_sample
        from stratflow.config import load_app_config

        cfg = load_app_config(profile='dev')
        original, labels = hourly_contextual_sample(n=1200, seed=19)
        shifted = original.copy()
        shifted.iloc[-240:] += 0.012
        params = load_instruction_library()['hourly_contextual'].parameters
        no_decay = replace(params, temporal_weighting='none')
        """),
        markdown("""
        ## Reproducible evaluation scenarios

        Model parameters remain fixed across experiments. The monitoring-only
        shift is an intentionally unfair/out-of-distribution scenario used to
        demonstrate PSI, KS and embedding-centroid drift responses.
        """),
        code("""
        configurations = [
            ('Baseline / 24h decay', original, params),
            ('Shifted / 24h decay', shifted, params),
            ('Baseline / no decay', original, no_decay),
        ]
        experiments = {}
        for name, series, instruction in configurations:
            experiments[name] = create_anomaly_rag_processor(cfg).run(
                series, instruction, template='hourly_contextual', known_labels=list(labels)
            )
        summary = pd.DataFrame([
            {'experiment': name, 'alerts': report.summary['anomalies'],
             'alert_rate': report.validation['monitor_alert_rate'],
             'psi': report.validation.get('psi'),
             'ks_p': report.validation.get('ks_pvalue_descriptive'),
             'embedding_shift': report.validation.get('embedding_centroid_shift'),
             'precision': report.validation.get('precision'),
             'recall': report.validation.get('recall')}
            for name, report in experiments.items()
        ]).set_index('experiment')
        display(summary)
        """),
        code("""
        figure, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=False)
        sns.barplot(x=summary.index, y=summary['alert_rate'], ax=axes[0], color='steelblue')
        sns.barplot(x=summary.index, y=summary['psi'], ax=axes[1], color='teal')
        axes[0].set_ylabel('Monitoring alert rate')
        axes[1].set_ylabel('PSI from training bins')
        for ax in axes: ax.tick_params(axis='x', rotation=12)
        plt.tight_layout()
        plt.show()
        """),
        markdown("""
        ## Drift flags and investigation priorities

        - **PSI:** distributional shift of raw values. Recalibrate research
          limits using instrument/time-of-day-specific history.
        - **KS:** descriptive two-sample measure with unreliable iid p-values
          on serially correlated windows. Prefer block bootstrap if formal
          significance is needed.
        - **Embedding centroid shift:** feature-space location relative to
          historical spread. Compare the original vector dimension, not PCA.
        - **Alert-rate ratio:** compare monitored rates with calibration. A
          zero calibration rate plus nonzero monitoring rate is escalated.
        - **Reviewed quality:** precision, recall, F1 and false-positive rate
          only exist with explicit human/synthetic reviewed labels.
        """),
        code("""
        for name, report in experiments.items():
            print('\\n', name)
            print('Warnings:', report.warnings or '(none)')
            print('No future reference:', report.validation['no_future_reference'])
            print('Time boundaries:', report.summary['reference_end'],
                  report.summary['calibration_end'], report.summary['monitor_end'])
        """),
        markdown("""
        ## Example controls and operating model

        | Control | Frequency | Owner / action |
        |---|---|---|
        | Ingestion integrity, gaps, duplicate timestamps | Every run | Data engineer: repair/reject inputs |
        | Calibration tail rates vs monitored alert rates | Daily | Model operator: triage unusual increases |
        | PSI, KS diagnostic, embedding centroid shift | Daily/weekly | Model owner: investigate changes |
        | Precision/recall on reviewed events | Monthly | Market-data SME: review sample |
        | Instrument-specific parameter stability | Quarterly | Quant/model owner: challenge and document |
        | Training leakage and baseline comparison | Each release | Independent reviewer: sign-off |

        ### Limitations and remediation

        Alerts have no causal interpretation. RAG nearest-neighbor retrieval
        may match inappropriate market regimes, and exponential recency weights
        may reduce historical diversity. Track missingness and preprocessing
        changes; **never update reference/calibration silently** or use a
        post-change holdout to tune thresholds without a fresh test set.

        Run `python scripts/build_methodology_report.py --format both --execute`
        to regenerate Word/PDF validation reports with figures from these cells.
        """),
    ])


if __name__ == "__main__":
    main()
