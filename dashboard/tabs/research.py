"""Research workspace: UI controls only, numeric logic in ResearchService."""
from __future__ import annotations

import matplotlib.pyplot as plt
import streamlit as st

from components.market_charts import plot_lines
from components.analysis_state import upload_identity, clear_results_on_change
from stratflow.market_scenarios import MARKET_CASES
from stratflow.services.research import (RESEARCH_GAP_METHODS, RESEARCH_DETECTORS, RESAMPLE_RULES,
                                         ResearchService)


def render(context) -> None:
    from stratflow.clients.context import LLMContext
    config = LLMContext.config_from(context)

    st.subheader("Research & Experimentation")
    st.caption("Compare repair methods on the same held-out observations; experiment with "
               "asset-aware frequency conversion. This workspace never publishes prices.")
    service = ResearchService(config)
    col_a, col_b = st.columns(2)
    scenario = col_a.selectbox("Synthetic instrument", MARKET_CASES,
                               format_func=lambda name: name.replace("_", " ").upper(),
                               key="research_scenario")
    upload = col_b.file_uploader("Or use a date/value CSV", type="csv", key="research_file")
    clear_results_on_change("research_dataset", (scenario, upload_identity(upload)),
                            ("research_comparison", "research_detector_comparison",
                             "research_resampled"))
    try:
        market = service.prepare_input(uploaded_csv=upload.getvalue() if upload else None,
                                       scenario=scenario, title=upload.name if upload else "")
    except (ValueError, TypeError, KeyError) as exc:
        st.error(f"Input could not be read: {exc}")
        return
    st.caption(f"{market.title} · {len(market.series)} rows · {market.units}")
    with st.expander("Gap-repair experiment", expanded=True):
        methods = st.multiselect("Compare gap-filling methodologies", RESEARCH_GAP_METHODS,
                                 default=["forward_fill", "linear", "kalman"],
                                 key="research_methods")
        left, middle, right = st.columns(3)
        fraction = left.slider("Synthetic withheld fraction", 0.00, 0.30, 0.10,
                               step=0.01, key="research_gap_fraction")
        seed = middle.number_input("Random seed", min_value=0, value=42,
                                   step=1, key="research_seed")
        retrospective = right.checkbox("Allow retrospective methods", value=True,
                                        key="research_lookahead",
                                        help="Interpolation and random forest use future observations.")
        clear_results_on_change("research_gap_settings",
                                (tuple(methods), fraction, int(seed), retrospective,
                                 scenario, upload_identity(upload)),
                                ("research_comparison",))
        if st.button("Compare gap-filling methods", type="primary", key="research_run"):
            try:
                st.session_state["research_comparison"] = service.compare_gap_methods(
                    market.series, methods, missing_fraction=fraction, seed=int(seed),
                    allow_lookahead=retrospective)
                st.session_state["research_comparison_title"] = market.title
            except (ValueError, TypeError) as exc:
                st.error(str(exc))
    result = st.session_state.get("research_comparison")
    if result is not None:
        st.markdown("**Method comparison — all methods receive identical masked timestamps**")
        st.dataframe(result.metrics, width="stretch")
        st.download_button("Download method comparison", result.metrics.to_csv(),
                           file_name="research_method_comparison.csv", mime="text/csv")
        selected = st.selectbox("Inspect repaired candidate", list(result.candidates),
                                key="research_preview_method") if result.candidates else None
        lines = {"Original reference": result.original, "Withheld observations": result.masked}
        if selected:
            lines[f"Candidate: {selected}"] = result.candidates[selected]
        fig = plot_lines(lines, title="Research-only gap reconstruction")
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        if selected:
            st.download_button("Download experimental candidate", result.candidates[selected].to_csv(
                index_label="date", header=["value"]), file_name="experimental_series.csv",
                mime="text/csv")

    with st.expander("Anomaly-detector research", expanded=False):
        st.caption("Compare how often numerical detectors flag observations. Without "
                   "reviewed bad-tick labels this is NOT an accuracy ranking.")
        detector_methods = st.multiselect("Compare anomaly detectors", RESEARCH_DETECTORS[:3],
                                          default=["statistical"],
                                          key="research_detection_methods")
        clear_results_on_change("research_detector_settings",
                                (tuple(detector_methods), scenario, upload_identity(upload)),
                                ("research_detector_comparison",))
        if st.button("Compare detector outputs", key="research_run_detection"):
            try:
                values = (market.transformed_series if market.transformed_series is not None
                          else market.series)
                st.session_state["research_detector_comparison"] = service.compare_detectors(
                    values, detector_methods)
            except (ValueError, TypeError) as exc:
                st.error(str(exc))
        report = st.session_state.get("research_detector_comparison")
        if report is not None:
            st.dataframe(report, width="stretch")
            st.download_button("Download detector comparison", report.to_csv(),
                               file_name="research_detector_comparison.csv", mime="text/csv")

    with st.expander("Resampling / frequency research", expanded=False):
        col1, col2 = st.columns(2)
        frequency = col1.selectbox("Output frequency", ["Original", "W-FRI", "MS", "QS"],
                                   key="research_frequency")
        rule = col2.selectbox("Financial aggregation", RESAMPLE_RULES,
                              key="research_aggregation",
                              help="Use last for spot/price levels, mean for yields/rates, "
                                   "compounded_return for decimal simple returns.")
        input_series = market.series
        clear_results_on_change("research_resample_settings",
                                (frequency, rule, scenario, upload_identity(upload)),
                                ("research_resampled",))
        if st.button("Preview resampling", key="research_resample"):
            try:
                st.session_state["research_resampled"] = service.resample(
                    input_series, frequency=frequency, rule=rule)
            except (ValueError, TypeError) as exc:
                st.error(str(exc))
        preview = st.session_state.get("research_resampled")
        if preview is not None:
            fig = plot_lines({"Input": input_series, "Resampled": preview},
                             title="Frequency-conversion experiment")
            st.pyplot(fig, width="stretch")
            plt.close(fig)
            st.download_button("Download resampled CSV", preview.to_csv(
                index_label="date", header=["value"]), file_name="resampled_research.csv",
                mime="text/csv")
    st.info("For source selection, human approvals, and publication use Time-Series Construction.")
