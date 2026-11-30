"""Unified anomaly detection workspace for numerical and RAG/proxy detectors."""
from __future__ import annotations

import json
import plotly.graph_objects as go
from stratflow.anomaly_rag.instructions import load_instruction_library, format_instruction_block, parse_instruction_block
import streamlit as st

from components.analysis_state import upload_identity, clear_results_on_change
from components.llm_trace_panel import remember_trace
from stratflow.monitoring.llm_trace import capture_trace
from stratflow.market_scenarios import MARKET_CASES
from stratflow.services.research import ResearchService, RESEARCH_DETECTORS


def render(context) -> None:
    from stratflow.clients.context import LLMContext
    config = LLMContext.config_from(context)

    st.subheader("Anomaly Detection")
    st.caption("A single workspace for statistical, ML, numeric-vector, RAG and proxy-RAG "
               "analysis. Use the shared connection for optional LLM explanations.")
    service = ResearchService(config)
    left, right = st.columns(2)
    scenario = left.selectbox("Synthetic instrument", MARKET_CASES, key="anom_market")
    upload = right.file_uploader("Or upload a date/value CSV", type="csv", key="anom_upload")
    try:
        dataset = service.prepare_input(uploaded_csv=upload.getvalue() if upload else None,
                                        scenario=scenario, title=upload.name if upload else "")
    except (ValueError, TypeError, KeyError) as exc:
        st.error(str(exc))
        return
    a, b, c = st.columns(3)
    method = a.selectbox("Anomaly method", RESEARCH_DETECTORS, key="anom_method")
    transform = b.selectbox("Data transformation", ["raw"] if method == "proxy_rag" else ["raw", "log_returns",
                                                       "simple_returns", "difference"],
                            index=1 if method != "proxy_rag" and dataset.transformed_series is not None and scenario in
                            {"equity", "fx_spot"} and not upload else 0,
                            key="anom_proxy_levels" if method == "proxy_rag" else "anom_transform")
    repair = c.checkbox("Forward-fill missing before screening", value=False,
                        key="anom_repair",
                        help="Experimental, causal data preparation; never writes back input.")
    instruction = None
    template = None
    if method in {"rag", "proxy_rag"}:
        prompts = service.anomaly_templates(method)
        if not prompts:
            st.error("There are no matching RAG prompts in llm_config/anomaly_instructions.yaml")
            return
        template = st.selectbox("Anomaly investigation prompt", prompts,
                                key="anom_template")
        base = load_instruction_library()[template].parameters
        block = st.text_area("Investigation instructions", format_instruction_block(base),
                             height="content", key=f"anom_block_{template}")
        try:
            instruction = parse_instruction_block(block, base=base)
        except (TypeError, ValueError) as exc:
            st.error(str(exc))
            return
    proxy_files = []
    example = False
    if method == "proxy_rag":
        proxy_files = st.file_uploader("Benchmark/proxy CSVs (one per index)", type="csv",
                                       accept_multiple_files=True, key="anom_proxies") or []
        if not proxy_files and not upload:
            example = st.checkbox("Use sample equity and matching benchmarks", value=True, key="anom_proxy_sample")
    clear_results_on_change("anomaly_settings",
                            (scenario, upload_identity(upload), method, transform, repair,
                             template, str(instruction), example, tuple(upload_identity(item) for item in proxy_files),
                             config.llm.provider, config.llm.model, config.llm.enabled),
                            ("unified_anomaly_result",))
    with st.expander("Analysis settings and limitations", expanded=False):
        st.caption(f"Shared LLM: {'enabled' if config.llm.enabled else 'disabled'} · "
                   f"{config.llm.provider} / {config.llm.model}")
        st.caption("RAG and vector methods may require embeddings and configured providers. "
                   "Anomaly flags are advisory; confirm suspected market events against "
                   "independent sources before changing data.")
    if st.button("Run anomaly detection", type="primary", key="anom_run"):
        try:
            input_series = service.prepare_detection_input(
                dataset.series, transform=transform, repair_missing=repair)
            proxies = service.parse_proxies([(item.name, item.getvalue())
                                             for item in proxy_files]) if proxy_files else None
            if example:
                from stratflow.anomaly_rag.proxies import generate_equity_proxy_case
                case = generate_equity_proxy_case()
                input_series = case.target
                proxies = case.proxies if instruction.proxy_mode == "basket" else case.proxies[["SP500"]]
            if method == "proxy_rag" and proxies is None:
                raise ValueError("Upload at least one benchmark for proxy RAG")
            if method != "proxy_rag" and proxies is not None:
                raise ValueError("Benchmarks can only be used with proxy RAG")
            if config.llm.enabled:
                with capture_trace("anomaly_detection") as trace:
                    output = service.detect(input_series, method, template=template,
                                            proxies=proxies, instruction=instruction)
                remember_trace(trace)
            else:
                output = service.detect(input_series, method, template=template,
                                        proxies=proxies, instruction=instruction)
            st.session_state["unified_anomaly_result"] = (input_series, output)
        except Exception as exc:  # noqa: BLE001 - external LLM and vector-backend UI boundary
            st.error(f"Anomaly analysis failed: {exc}")
    saved = st.session_state.get("unified_anomaly_result")
    if saved is None:
        return
    input_series, output = saved
    st.markdown(f"**Results · {output.method}**")
    c1, c2, c3 = st.columns(3)
    c1.metric("Flagged observations", int(output.data["is_anomaly"].sum()))
    c2.metric("Scored observations", len(output.data))
    c3.metric("Detection threshold", f"{output.threshold:.4f}")
    figure = go.Figure()
    figure.add_scatter(x=input_series.index, y=input_series, name="Input")
    flagged = output.data.loc[output.data["is_anomaly"]]
    figure.add_scatter(x=flagged.index, y=input_series.reindex(flagged.index), mode="markers", name="Flagged")
    st.plotly_chart(figure, key="anomaly_results_plot")
    if output.raw_rag_report:
        report = output.raw_rag_report.to_dict()
        st.json({k: report[k] for k in ("parameters", "validation", "summary", "warnings")}, expanded=False)
        st.download_button("Download investigation report", output.raw_rag_report.to_markdown(),
                           "anomaly_rag.md", "text/markdown")
        st.download_button("Download RAG investigation", json.dumps(report, default=str),
                           "anomaly_rag.json", "application/json")
    st.dataframe(output.data[output.data["is_anomaly"]], width="stretch")
    st.caption(output.explanation)
    st.download_button("Download anomaly scores", output.data.to_csv(index_label="date"),
                       file_name="anomaly_scores.csv", mime="text/csv")
    if output.nearest_patterns:
        with st.expander("Related historical patterns"):
            st.json(output.nearest_patterns)
