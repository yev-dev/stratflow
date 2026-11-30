"""Document Intelligence presentation: indexed files, grounded retrieval and reports.

Application services are injected through the portable document_intelligence facade.
"""

from dataclasses import replace
from datetime import date, timedelta
from stratflow.utils.analyst import current_analyst
from uuid import uuid4
from pathlib import Path
import sqlite3

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from components.agent_template_form import render_agent_template_form
from components.llm_trace_panel import remember_trace
from stratflow.monitoring.llm_trace import capture_trace

from document_intelligence import DocumentInput, Question
from stratflow.integrations.document_intelligence import create_document_intelligence
from stratflow.clients.budgeted import LLMCallBudgetExceeded, ProviderRateLimitPaused
from stratflow.config import AppConfig
from stratflow.db.factory import create_db_store
from stratflow.processor.index import DEFAULT_DOCUMENT_TYPES
from stratflow.market_data import (MarketDataQuery, available_market_data_providers,
                                   market_query_from_prompt, parse_tickers)
from stratflow.visualization.market_charts import market_figure
from stratflow.tools.documents import document_files
from stratflow.utils.paths import resolve_app_paths


def _service(config: AppConfig, *, embedding_model: str | None = None,
             processor: str = "data_insights"):
    """The only UI-to-business boundary; no index/LLM/agent logic lives here."""
    selected = config if not embedding_model else replace(
        config, embedding=replace(config.embedding, model=embedding_model))
    return create_document_intelligence(selected, processor=processor)


def _embedding_controls(config: AppConfig) -> str:
    st.markdown("#### Indexing settings")
    model = config.embedding.model
    st.caption(f"Active embedding model: {model}")
    st.caption("The LLM provider, model, client and session credentials come from the "
               "shared StratFlow connection. Embedding models are configured independently; "
               "changing one requires re-indexing affected documents.")
    return model


def _index_files(config: AppConfig, model: str, items: list[tuple[str, bytes]],
                 *, document_type: str | None = None, scope: str = "main") -> None:
    if not items:
        return
    try:
        service = _service(config, embedding_model=model)
        results = service.ingest(
            [DocumentInput(name, raw, document_type or "Reference Document", scope)
             for name, raw in items], embedding_model=model)
        st.success(f"Indexed {len(results)} files")
        st.dataframe(results, width="stretch")
    except (ValueError, OSError, RuntimeError, ImportError, KeyError) as exc:
        st.error(f"Indexing failed: {exc}")


def _upload_main_documents(config: AppConfig, embedding_model: str) -> None:
    paths = resolve_app_paths(create=True)
    types = _service(config).document_types()
    category = st.selectbox("Document type (optional)", types,
                            index=types.index("Reference Document"),
                            key="insight_upload_category")
    uploads = st.file_uploader("Upload PDFs, Word, Markdown, CSV or text",
                               type=["pdf", "docx", "md", "txt", "csv"],
                               accept_multiple_files=True, key="insight_uploads")
    if st.button("Index uploaded files", disabled=not uploads, key="index_uploads"):
        _index_files(config, embedding_model,
                     [(upload.name, upload.getvalue()) for upload in uploads],
                     document_type=category)

    st.caption(f"Batch directory: `{paths.uploads}`")
    folder = st.text_input("Batch import path", str(paths.uploads), key="insight_batch_dir")
    if st.button("Index batch directory", key="index_folder"):
        try:
            target = Path(folder).expanduser().resolve()
            if not target.is_relative_to(paths.uploads.resolve()):
                raise ValueError("Dashboard batch imports must be within ~/stratflow/uploads")
            files = document_files(target)
            if not files:
                st.info("No supported documents in that directory")
            else:
                _index_files(config, embedding_model,
                             [(path.name, path.read_bytes()) for path in files],
                             document_type=category)
        except (OSError, ValueError) as exc:
            st.error(f"Batch import failed: {exc}")


def _document_table(config: AppConfig, embedding_model: str, *, scope: str) -> None:
    service = _service(config, embedding_model=embedding_model)
    docs = service.list_documents(scope=scope)
    types = service.document_types()
    if not docs:
        st.info("No indexed documents in this collection")
        return
    filter_type = st.selectbox("Filter table by document type", ["All types", *types],
                               key=f"insight_table_type_{scope}")
    docs = ([row for row in docs if row["document_type"] == filter_type]
            if filter_type != "All types" else docs)
    if not docs:
        st.info("No documents match that type")
        return
    rows = pd.DataFrame([{
        "Select": False, "Document name": row["name"],
        "Document type": row["document_type"], "Format": row["file_type"].upper(),
        "Chunks": row["chunk_count"], "Embedding model": row["embedding_model"],
        "Indexed (UTC)": row["indexed_at"],
        "Size (bytes)": row["file_size_bytes"],
        "Vector backend": row["vector_storage_backend"],
    } for row in docs])
    st.caption(f"{len(docs)} documents — scroll to view more; tick rows for bulk actions")
    selected = st.data_editor(
        rows, height=310, width="stretch", hide_index=True, num_rows="fixed",
        disabled=["Document name", "Document type", "Format", "Chunks",
                  "Embedding model", "Indexed (UTC)", "Size (bytes)", "Vector backend"],
        column_config={
            "Select": st.column_config.CheckboxColumn("Select", required=True, width="small"),
            "Document name": st.column_config.TextColumn("Document name", width="medium"),
            "Document type": st.column_config.TextColumn("Document type", width="medium"),
        },
        key=f"insight_document_grid_{scope}_{filter_type}",
    )
    selected_ids = [row["id"] for position, row in enumerate(docs)
                    if bool(selected.iloc[position]["Select"])]
    st.caption(f"{len(selected_ids)} selected")
    with st.expander("Index metadata and document summary", expanded=False):
        ids = [row["id"] for row in docs]
        labels = {row["id"]: row["name"] for row in docs}
        inspected = st.selectbox("Inspect document", ids,
                                 format_func=lambda value: labels[value],
                                 key=f"insight_inspect_doc_{scope}")
        info = next(row for row in docs if row["id"] == inspected)
        st.caption(
            f"Summary index: SQLite + NumPy ({info['distance_metric']}), "
            f"dimensions: {info['summary_embedding_dimensions'] or 'not yet embedded'}. "
            f"Full text: {info['full_text_backend'] or config.rag.full_text_backend} "
            f"({info['full_text_status']}); collection: "
            f"{info['full_text_collection'] or 'not built yet'}"
        )
        st.caption(
            f"Indexed: {info['indexed_at']} · File: {info['file_size_bytes']:,} bytes · "
            f"Chunks: {info['chunk_count']} · Embedding model: {info['embedding_model']} · "
            f"Summary: {info['summary_method']}"
        )
        field_key = f"insight_summary_editor_{inspected}"
        summary = st.text_area("Saved document summary", value=info["summary_text"],
                               height=135, key=field_key)
        if st.button("Save document summary", key=f"insight_save_summary_{inspected}"):
            try:
                service.update_summary(inspected, summary)
                st.success("Document summary saved to SQLite")
                st.session_state.pop(field_key, None)
                st.rerun()
            except (ValueError, OSError, RuntimeError) as exc:
                st.error(f"Summary update failed: {exc}")
    if scope == "main":
        category = st.selectbox("Assign selected documents to type", types,
                                key="insight_assign_category")
        if st.button("Apply document type", disabled=not selected_ids,
                     key="insight_assign_doc_types"):
            try:
                count = service.set_document_type(selected_ids, category)
                st.success(f"Updated {count} documents")
                st.rerun()
            except (ValueError, OSError) as exc:
                st.error(str(exc))
    if st.button("Re-index selected using current model", disabled=not selected_ids,
                 key=f"insight_reindex_{scope}"):
        try:
            result = service.reindex(selected_ids, embedding_model=embedding_model)
            failures = [row for row in result if row["status"] == "failed"]
            st.success(f"Re-indexed {len(result) - len(failures)} documents")
            if failures:
                st.warning(f"{len(failures)} documents failed re-indexing")
                st.dataframe(failures, width="stretch")
            else:
                st.rerun()
        except (ValueError, OSError, RuntimeError) as exc:
            st.error(f"Re-indexing failed: {exc}")
    confirmation = st.checkbox("I confirm permanent deletion of selected documents",
                               key=f"insight_confirm_delete_{scope}")
    if st.button("Delete selected documents", disabled=not selected_ids or not confirmation,
                 key=f"insight_bulk_delete_{scope}"):
        count = service.delete_documents(selected_ids)
        st.success(f"Deleted {count} documents and their stored source files")
        st.rerun()


def _document_types(config: AppConfig) -> None:
    service = _service(config)
    names = service.document_types()
    all_docs = service.list_documents(scope="main") + service.list_documents(scope="reference")
    counts = {name: sum(row["document_type"] == name for row in all_docs)
              for name in names}
    st.dataframe(pd.DataFrame([{"Document type": name, "Documents": counts[name]}
                              for name in names]), height=265, width="stretch", hide_index=True)
    with st.form("insight_add_type", clear_on_submit=True):
        new_name = st.text_input("New document type", placeholder="e.g. Trading Desk Commentary")
        add = st.form_submit_button("Add document type")
    if add:
        try:
            service.add_document_type(new_name)
            st.success(f"Added type: {new_name.strip()}")
            st.rerun()
        except (ValueError, OSError, sqlite3.IntegrityError) as exc:
            st.error(f"Could not add type: {exc}")
    removable = [name for name in names if name not in DEFAULT_DOCUMENT_TYPES]
    if removable:
        name = st.selectbox("Remove unused custom type", removable,
                            key="insight_remove_type")
        if st.button("Delete unused type", key="insight_remove_type_btn"):
            try:
                service.delete_document_type(name)
                st.success(f"Removed type: {name}")
                st.rerun()
            except (ValueError, OSError) as exc:
                st.error(str(exc))


def _comparison_upload(config: AppConfig, embedding_model: str) -> None:
    st.caption("Comparison documents are indexed separately from the main corpus. "
               "Their type is always Reference Document.")
    reference = st.file_uploader("Upload a comparison document",
                                 type=["pdf", "docx", "md", "txt", "csv"],
                                 accept_multiple_files=False,
                                 key="insight_reference_upload")
    if st.button("Index reference document", disabled=reference is None,
                 key="insight_index_reference"):
        _index_files(config, embedding_model, [(reference.name, reference.getvalue())],
                     scope="reference", document_type="Reference Document")
    _document_table(config, embedding_model, scope="reference")


def _maintenance(config: AppConfig) -> str:
    embedding_model = _embedding_controls(config)
    st.divider()
    st.markdown("#### Document library")
    upload, indexed, categories, comparison = st.tabs(
        ["Index", "Documents", "Types", "References"]
    )
    with upload:
        _upload_main_documents(config, embedding_model)
    with indexed:
        _document_table(config, embedding_model, scope="main")
    with categories:
        _document_types(config)
    with comparison:
        _comparison_upload(config, embedding_model)
    return embedding_model


def render(context) -> None:
    from stratflow.clients.context import LLMContext
    config = LLMContext.config_from(context)

    st.subheader("Document Intelligence")
    st.caption("Portable, evidence-grounded research: two-stage RAG, semantic search, "
               "reference comparison, document library and reports. Uses the shared "
               "StratFlow LLM connection for model selection.")
    show_panel = st.toggle("Show right-hand maintenance panel", value=True,
                           key="insight_show_panel")
    if show_panel:
        main, side = st.columns([2.5, 2.0], gap="large")
        with side:
            embedding_model = _maintenance(config)
        st.session_state["docintel_embedding_selection"] = embedding_model
    else:
        main = st.container()
    embedding_model = config.embedding.model
    provider, model = config.llm.provider, config.llm.model
    with main:
        st.caption(f"Active LLM: {provider} / {model} ({config.llm.mode}); "
                   f"enabled: {config.llm.enabled}")
        processor = st.selectbox("Workflow processor", ["data_insights", "time_series"],
                                 format_func=lambda s: "Data Insight Processor"
                                 if s == "data_insights" else "Time Series Processor",
                                 key="insight_processor")
        prompt_state = render_agent_template_form(
            scope="data_insights", settings=config.agent_templates,
            key_prefix="insight_agent", default_template="custom", expanded=True,
        )
        prompt = prompt_state.prompt
        with st.expander("LLM request budget / batching", expanded=False):
            st.caption("For GitHub Copilot or other hosted models: context splitting can "
                       "increase call count. Budgeted mode sends one request when "
                       "possible and uses a small, paced map/reduce only when needed. "
                       "It cannot reset quotas or override a provider's rate limit.")
            st.caption("Standard = one LiteLLM request with no stratflow call cap; "
                       "Batched = map/reduce for long context; "
                       "Budgeted = bounded, paced calls. Provider quotas still apply.")
            request_max_calls = st.number_input(
                "Maximum provider calls per workflow", min_value=1, max_value=20,
                value=5, key="insight_request_max_calls",
            )
            request_segments = st.number_input(
                "Maximum evidence batches", min_value=1,
                max_value=int(request_max_calls),
                value=min(3, int(request_max_calls)), key="insight_request_segments",
            )
            request_spacing = st.number_input(
                "Minimum time between requests (seconds)",
                min_value=0.0, max_value=60.0, step=0.5,
                value=3.0, key="insight_request_spacing",
            )
            retrieval_top_k = st.slider(
                "Maximum retrieved passages per search", min_value=1, max_value=10,
                value=min(config.rag.top_k, 10), key="insight_retrieval_top_k",
            )
            st.caption("The limit includes planner and answer calls for this workflow. "
                       "Keep ReAct off to minimise model calls. Exceeding the budget "
                       "stops the operation; it does not silently omit documents.")
        react_mode = st.checkbox("Use ReAct multi-step tool investigation",
                                 value=False, key="insight_use_react",
                                 help="A bounded LangGraph reason/tool/observation loop. "
                                      "The selected template restricts available tools.")
        with st.expander("Market data tools (optional)"):
            sources = available_market_data_providers()
            market_provider = st.selectbox(
                "Market data source", sources,
                index=sources.index(config.market_data.provider)
                if config.market_data.provider in sources else 0,
                key="insight_market_provider",
            )
            ticker_input = st.text_input(
                "Tickers (comma-separated; optional when provided in prompt)",
                placeholder="AAPL, MSFT, SPY or synthetic ALFA, BETA, DEMOIDX",
                key="insight_tickers",
            )
            market_operation = st.selectbox(
                "Market data operation", ["Auto from prompt", "Latest", "Historical", "Fundamentals"],
                key="insight_market_operation",
            )
            market_interval = st.selectbox(
                "Historical frequency", ["1d", "1wk", "1mo"],
                index=["1d", "1wk", "1mo"].index(config.market_data.default_interval),
                key="insight_market_interval",
            )
            market_chart = st.selectbox("Chart", ["auto", "none", "line", "pie"],
                                        key="insight_market_chart")
            market_metric = st.selectbox("Pie chart metric", ["market_cap", "total_revenue",
                                                              "sector_counts"],
                                         key="insight_market_pie_metric")
            market_start = st.date_input("Historical start date", value=date.today() -
                                         timedelta(days=365), key="insight_market_start")
            market_end = st.date_input("Historical end date", value=date.today(),
                                       key="insight_market_end")
            st.caption("Local storage is offline. Yahoo Finance requires the optional "
                       "`market_data` dependency; data may be delayed or incomplete. "
                       "A pie chart is for fundamentals (market cap/revenue), not stock prices.")
        docs = []
        series_id = None
        selected_types = None
        reference_id = None
        full_document_scan = config.rag.retrieval_mode == "full_scan"
        if processor == "data_insights":
            full_document_scan = st.checkbox(
                "Full scan first (search all eligible documents)",
                value=full_document_scan, key="insight_full_document_scan",
                help="When unchecked, search SQLite/NumPy document-summary vectors "
                     "and shortlist the closest documents before searching their "
                     "full-text passages. When checked, bypass summary shortlisting "
                     "and search every eligible document; this may create many "
                     "on-demand embeddings and consume hosted-provider quota.",
            )
            st.caption(
                f"Retrieval: {'full scan' if full_document_scan else 'summary first'} "
                f"· Summary catalogue: SQLite + NumPy "
                f"· Full-text store: {config.rag.full_text_backend} "
                f"· Summary shortlist: {config.rag.summary_top_n} document(s)"
            )
            service = _service(config, embedding_model=embedding_model)
            docs = service.list_documents(scope="main")
            categories = service.document_types()
            references = service.list_documents(scope="reference")
            selected_types_input = st.multiselect(
                "Document types to search (empty = all)", categories,
                help="For example, select Market Risk View and Research Note together.",
                key="insight_search_types",
            )
            selected_types = selected_types_input or None
            if selected_types:
                docs = [row for row in docs if row["document_type"] in selected_types]
            doc_labels = {row["id"]: row["name"] for row in docs}
            active = st.multiselect("Documents to search (empty = all)", list(doc_labels),
                                    format_func=lambda identifier: doc_labels[identifier],
                                    key="insight_source_selection")
            selected_ids = active or None
            use_reference = st.checkbox("Compare with a separately indexed reference document",
                                        key="insight_compare_toggle")
            if use_reference:
                if not references:
                    st.warning("Index a document in Maintenance → References first.")
                else:
                    reference_labels = {row["id"]: row["name"] for row in references}
                    reference_id = st.selectbox(
                        "Reference document to compare against the main index",
                        list(reference_labels),
                        format_func=lambda identifier: reference_labels[identifier],
                        key="insight_selected_reference",
                    )
                    st.caption("The reference stays outside the main retrieval corpus; "
                               "the workflow retrieves passages from both sides separately.")
        else:
            selected_ids = None
            with create_db_store(config.database) as db:
                series = db.list_series()
            if series:
                series_id = st.selectbox("Stored time series", [s["series_id"] for s in series],
                                         key="insight_series")
            else:
                st.warning("No saved series. Save one using the Anomaly tab or CLI.")

        if processor == "data_insights":
            with st.expander("Semantic search — inspect evidence without an LLM", expanded=False):
                search_query = st.text_input("Search indexed documents", key="docintel_semantic_query",
                    placeholder="e.g. Which documents discuss credit spread widening?")
                if st.button("Search passages", key="docintel_semantic_execute",
                             disabled=not search_query.strip()):
                    try:
                        hits = _service(config, embedding_model=embedding_model).search(
                            search_query, embedding_model=embedding_model,
                            limit=int(retrieval_top_k), scope="main",
                            document_ids=tuple(selected_ids or ()),
                            document_types=tuple(selected_types or ()),
                            full_scan=full_document_scan)
                        st.session_state["docintel_search_hits"] = hits
                    except (ValueError, OSError, RuntimeError) as exc:
                        st.error(f"Retrieval failed: {exc}")
                for hit in st.session_state.get("docintel_search_hits", ()):
                    st.markdown(f"**{hit.citation}** · similarity {hit.similarity:.3f}")
                    st.write(hit.text)

        if not config.llm.enabled:
            st.info("Enable the selected LLM in the connection panel to ask grounded questions. "
                    "Document indexing and semantic search remain available without an LLM.")
        with st.expander("Workflow stage instructions"):
            stage_inputs = {stage: st.text_area(f"{stage.title()} instructions", height="content",
                            key=f"docintel_instructions_{stage}") for stage in
                            ("planning", "retrieval", "synthesis")}
        if st.button("Run Document Intelligence workflow", type="primary",
                     disabled=not config.llm.enabled or not prompt.strip() or
                     (processor == "data_insights" and use_reference and not reference_id),
                     key="insight_run"):
            trace = None
            audit = {"run_id": uuid4().hex, "analyst": current_analyst(), "processor": processor,
                     "stage_instructions": {k: v for k, v in stage_inputs.items() if v.strip()},
                     "model": config.llm.model}
            with create_db_store(config.database) as store:
                store.record_operation("document_intelligence", "workflow_requested", audit)
            try:
                market_request = None
                market_settings = replace(config.market_data, provider=market_provider)
                if ticker_input.strip():
                    tickers = parse_tickers(ticker_input, limit=market_settings.max_tickers)
                    inferred = market_query_from_prompt(prompt, provider=market_provider)
                    action = ({"Latest": "latest", "Historical": "historical",
                               "Fundamentals": "fundamentals"}.get(market_operation)
                              or (inferred.action if inferred else "latest"))
                    market_request = MarketDataQuery(
                        action=action, tickers=tickers, provider=market_provider,
                        start=market_start.isoformat() if action == "historical" else None,
                        end=market_end.isoformat() if action == "historical" else None,
                        interval=market_interval, chart=market_chart, metric=market_metric,
                    )
                # The LLM provider/model/token are injected by the shared connection.
                # Request-specific budget controls do not override that identity.
                llm_settings = replace(
                    config.llm,
                    budget_max_calls=int(request_max_calls),
                    budget_max_segments=int(request_segments),
                    budget_min_interval_seconds=float(request_spacing),
                )
                settings = replace(config, llm=llm_settings,
                                   market_data=market_settings,
                                   embedding=replace(config.embedding, model=embedding_model),
                                   rag=replace(
                                       config.rag, top_k=int(retrieval_top_k),
                                       retrieval_mode=("full_scan" if full_document_scan
                                                       else "summary_first")))
                with capture_trace("document_intelligence") as trace:
                    with st.spinner("Retrieving evidence and generating a grounded answer..."):
                        service = _service(settings, processor=processor)
                        result = service.ask(Question(
                            prompt=prompt, stage_instructions=stage_inputs,
                            document_ids=tuple(selected_ids or ()),
                            document_types=tuple(selected_types or ()),
                            reference_document_id=reference_id,
                            series_id=series_id, market_query=market_request,
                            allowed_tools=tuple(prompt_state.tools or ()),
                            use_react=react_mode,
                            max_agent_steps=config.construction.max_agent_steps))
                with create_db_store(config.database) as store:
                    store.record_operation("document_intelligence", "workflow_completed",
                                           {**audit, "tools": list(result.tools)})
                st.session_state["insight_last_result"] = result
                st.session_state["insight_last_prompt"] = prompt
            except (ProviderRateLimitPaused, LLMCallBudgetExceeded) as exc:
                with create_db_store(config.database) as store:
                    store.record_operation("document_intelligence", "workflow_paused",
                                           {**audit, "error_type": type(exc).__name__})
                st.warning(str(exc))
            except Exception as exc:  # noqa: BLE001 -- provider-specific exceptions
                with create_db_store(config.database) as store:
                    store.record_operation("document_intelligence", "workflow_failed",
                                           {**audit, "error_type": type(exc).__name__})
                status = getattr(exc, "status_code", None)
                if status == 429:
                    st.warning("Provider returned HTTP 429. Wait for its reset window; "
                               "reduce retrieved passages or model calls before retrying.")
                elif status in {401, 403}:
                    st.error("Model request denied (HTTP 401/403). Verify credentials, "
                             "model entitlements and usage allowances.")
                else:
                    st.error(f"Workflow failed: {type(exc).__name__}")
            finally:
                if trace is not None:
                    remember_trace(trace)
        with st.expander("Historical document workflow instructions"):
            with create_db_store(config.database) as store:
                records = store.get_operations("document_intelligence")
            if records:
                selected = st.selectbox("Document workflow event", range(len(records)),
                    format_func=lambda i: f"{records[i]['created_at']} · {records[i]['kind']} · {records[i]['details']['analyst']}")
                st.json(records[selected]["details"])
            else:
                st.caption("No document workflows recorded yet.")
        result = st.session_state.get("insight_last_result")
        if result:
            st.markdown("#### Answer")
            st.markdown(result.answer)
            st.caption(f"Model: {result.model} | Tools: {', '.join(result.tools)}")
            retrieval = getattr(result, "document_retrieval", None) or {}
            if retrieval and retrieval.get("eligible", 0):
                st.caption(
                    f"Document retrieval: {retrieval.get('mode', 'unknown')} · "
                    f"{retrieval.get('shortlisted', 0)} / "
                    f"{retrieval.get('eligible', 0)} documents searched · "
                    f"Full-text backend: {retrieval.get('full_text_backend', 'unknown')}"
                )
                if retrieval.get("summary_matches"):
                    with st.expander("Summary shortlist (document-level matches)"):
                        st.dataframe(pd.DataFrame([
                            {"Document": row["name"], "Type": row["document_type"],
                             "Summary similarity": round(row["similarity"], 4)}
                            for row in retrieval["summary_matches"]
                        ]), width="stretch", hide_index=True)
            for item in result.market_data:
                st.markdown(f"#### {item.action.title()} market data · {item.provider}")
                st.dataframe(item.frame, width="stretch", hide_index=True)
                for warning in item.warnings:
                    st.warning(warning)
            for chart in result.charts:
                fig = market_figure(chart)
                try:
                    st.pyplot(fig, clear_figure=False)
                finally:
                    plt.close(fig)
                st.caption(chart.caption)
            if result.sources:
                with st.expander(f"Retrieved evidence ({len(result.sources)} passages)"):
                    for source in result.sources:
                        st.markdown(f"**{source.citation}** · {source.document_type} "
                                    f"· similarity {source.similarity:.3f}")
                        st.write(source.text)
            st.markdown("#### Export answer")
            saved_prompt = st.session_state.get("insight_last_prompt", "")
            word, pdf = st.columns(2)
            try:
                with word:
                    st.download_button("Download Word report",
                                       data=_service(config).report(result, saved_prompt,
                                                                    format="docx"),
                                       file_name="stratflow_document_intelligence_answer.docx",
                                       mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                                       key="insight_export_word")
                with pdf:
                    st.download_button("Download PDF report",
                                       data=_service(config).report(result, saved_prompt,
                                                                    format="pdf"),
                                       file_name="stratflow_document_intelligence_answer.pdf",
                                       mime="application/pdf", key="insight_export_pdf")
            except (ImportError, RuntimeError, ValueError) as exc:
                st.warning(f"Report export is unavailable: {exc}. Install the reporting extra.")
