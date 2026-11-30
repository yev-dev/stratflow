"""Model Evaluation UI: repair benchmarks, labelled anomaly accuracy and drift."""
from __future__ import annotations

import matplotlib.pyplot as plt
from uuid import uuid4
import streamlit as st

from components.market_charts import plot_drift
from components.analysis_state import upload_identity, clear_results_on_change
from stratflow.market_scenarios import MARKET_CASES
from stratflow.services.research import (ModelEvaluationService, RESEARCH_DETECTORS,
                                         RESEARCH_GAP_METHODS, ResearchService)


def render(context) -> None:
    from stratflow.clients.context import LLMContext
    config = LLMContext.config_from(context)

    st.subheader("Model Evaluation")
    st.caption("Benchmark reconstruction, compare reviewed anomaly labels and measure "
               "drift. Evaluation results are evidence—not automatic approval for publication.")
    service = ModelEvaluationService(config)
    option = st.selectbox("Example financial instrument", MARKET_CASES,
                          format_func=lambda x: x.upper().replace("_", " "),
                          key="evaluation_scenario")
    uploaded = st.file_uploader("Or upload a dated numeric CSV", type="csv", key="evaluation_data")
    clear_results_on_change("evaluation_dataset", (option, upload_identity(uploaded)),
                            ("evaluation_gap_result", "evaluation_detector_result",
                             "evaluation_drift_result"))
    try:
        market = ResearchService.prepare_input(
            uploaded_csv=uploaded.getvalue() if uploaded else None,
            scenario=option, title=uploaded.name if uploaded else "")
    except (ValueError, TypeError, KeyError) as exc:
        st.error(str(exc))
        return
    gap_tab, detection_tab, drift_tab = st.tabs([
        "Gap-filling backtest", "Detector accuracy", "Data drift"])
    with gap_tab:
        methods = st.multiselect("Methods to benchmark", RESEARCH_GAP_METHODS,
                                 default=["forward_fill", "linear", "kalman"],
                                 key="evaluation_gap_methods")
        c1, c2, c3 = st.columns(3)
        fraction = c1.slider("Holdout fraction", 0.01, 0.30, 0.10,
                             key="evaluation_gap_fraction")
        seed = c2.number_input("Backtest seed", min_value=0, value=2026,
                               key="evaluation_seed")
        lookahead = c3.checkbox("Retrospective evaluation", value=True,
                                key="evaluation_lookahead")
        clear_results_on_change("evaluation_gap_settings",
                                (tuple(methods), fraction, int(seed), lookahead,
                                 option, upload_identity(uploaded)),
                                ("evaluation_gap_result",))
        if st.button("Run reconstruction benchmark", key="evaluation_run_gap"):
            try:
                st.session_state["evaluation_gap_result"] = service.backtest_gap_methods(
                    market.series, methods, missing_fraction=fraction,
                    seed=int(seed), allow_lookahead=lookahead)
            except (ValueError, TypeError) as exc:
                st.error(str(exc))
        result = st.session_state.get("evaluation_gap_result")
        if result is not None:
            st.dataframe(result.metrics, width="stretch")
            st.download_button("Download gap-backtest metrics", result.metrics.to_csv(),
                               "gap_backtest.csv", "text/csv")
            st.caption("Holdout values are sampled from observed history. These results do "
                       "not establish out-of-time forecasting accuracy, particularly for "
                       "retrospective methods.")
    with detection_tab:
        methods = st.multiselect("Anomaly detectors", RESEARCH_DETECTORS[:3],
                                 default=["statistical"], key="evaluation_detectors")
        labels_file = st.file_uploader("Reviewed anomaly labels (CSV with date column); "
                                       "optional for synthetic examples", type="csv",
                                       key="evaluation_labels")
        st.caption("The simulated instrument has known injected anomalies. With a real "
                   "upload, provide independent labels for F1/precision/recall.")
        clear_results_on_change("evaluation_detector_settings",
                                (tuple(methods), upload_identity(labels_file), option,
                                 upload_identity(uploaded)),
                                ("evaluation_detector_result",))
        if st.button("Compare labelled detection", key="evaluation_run_detection"):
            try:
                truth = (service.read_labels_csv(labels_file.getvalue()) if labels_file
                         else market.known_anomalies)
                values = market.transformed_series if market.transformed_series is not None else market.series
                st.session_state["evaluation_detector_result"] = service.evaluate_detectors(
                    values, methods, known_anomalies=truth)
            except (ValueError, TypeError) as exc:
                st.error(str(exc))
        detector_result = st.session_state.get("evaluation_detector_result")
        if detector_result is not None:
            st.dataframe(detector_result.metrics, width="stretch")
            st.download_button("Download detector metrics", detector_result.metrics.to_csv(),
                               "detector_metrics.csv", "text/csv")
            st.caption("Scores are measured on each detector's monitoring timestamps. "
                       "Daily labels, event tolerances and market-regime effects require SME review.")
    with drift_tab:
        st.caption("Compare a fixed reference period with a later current period in the same units.")
        current = st.file_uploader("Current-period CSV (optional)", type="csv",
                                   key="evaluation_current")
        c1, c2 = st.columns(2)
        ref_fraction = c1.slider("Reference share of observations", 0.50, 0.80,
                                 0.65, step=0.05, key="evaluation_split")
        c2.caption("When no second CSV is provided, use a chronological split of the "
                   "selected series.")
        clear_results_on_change("evaluation_drift_settings",
                                (upload_identity(current), ref_fraction, option,
                                 upload_identity(uploaded)),
                                ("evaluation_drift_result",))
        if st.button("Measure distribution drift", key="evaluation_run_drift"):
            try:
                if current:
                    observed = ResearchService.prepare_input(
                        uploaded_csv=current.getvalue(), scenario=option).series
                    reference = market.series
                else:
                    boundary = int(len(market.series) * ref_fraction)
                    reference = market.series.iloc[:boundary]
                    observed = market.series.iloc[boundary:]
                report = service.evaluate_drift(reference, observed)
                st.session_state["evaluation_drift_result"] = (reference, observed, report)
            except (ValueError, TypeError, KeyError) as exc:
                st.error(str(exc))
        drift_result = st.session_state.get("evaluation_drift_result")
        if drift_result is not None:
            reference, observed, report = drift_result
            metrics = report.metrics
            c1, c2, c3 = st.columns(3)
            c1.metric("PSI", f"{metrics['psi']:.3f}")
            c2.metric("KS statistic", f"{metrics['ks_statistic']:.3f}")
            c3.metric("Missing-rate change", f"{metrics['missing_rate_delta']:+.1%}")
            for warning in report.warnings:
                st.warning(warning)
            fig = plot_drift(reference, observed)
            st.pyplot(fig, width="stretch")
            plt.close(fig)
            st.json(metrics)
            st.caption("PSI/KS quantify shifts, not the correctness of a model. KS p-values "
                       "are descriptive for autocorrelated financial observations.")

    with st.expander("Save evaluation evidence (optional)", expanded=False):
        st.caption("Record the input series and evaluation metrics in SQLite for audit. "
                   "This does not publish or approve a reconstructed series.")
        available = {}
        if report := st.session_state.get("evaluation_gap_result"):
            available["gap"] = report
        if report := st.session_state.get("evaluation_detector_result"):
            available["detector"] = report
        if report := st.session_state.get("evaluation_drift_result"):
            available["drift"] = report[2]
        if available:
            category = st.selectbox("Evidence to record", list(available),
                                    key="evaluation_audit_kind")
            if "evaluation_default_id" not in st.session_state:
                st.session_state["evaluation_default_id"] = f"evaluation_{uuid4().hex[:12]}"
            series_id = st.text_input("Unique evaluation ID",
                                      value=st.session_state["evaluation_default_id"],
                                      key="evaluation_audit_id",
                                      help="Use a new ID for each audit; previous evidence cannot be overwritten.")
            if st.button("Record evaluation evidence", key="evaluation_audit_save"):
                try:
                    service.record_result(series_id=series_id, original=market.series,
                                          result_kind=category, report=available[category])
                    st.success("Evaluation evidence recorded; no constructed series published.")
                except (ValueError, TypeError, OSError, RuntimeError) as exc:
                    st.error(f"Could not save evaluation evidence: {exc}")
        else:
            st.caption("Run a benchmark or monitoring check before saving evidence.")
