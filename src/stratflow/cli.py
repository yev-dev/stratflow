"""CLI for anomaly detection, gap repair and persistent time-series operations."""

import argparse
import json
import os
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from stratflow.anomaly_rag.batch import read_jobs, run_batch
from stratflow.anomaly_rag.instructions import load_instruction_library, parse_proxy_weights
from stratflow.anomaly_rag.proxies import generate_equity_proxy_case
from stratflow.clients import configure_llm, create_embedding_client, list_ollama_models
from stratflow.config import GAP_METHODS, PROFILES, load_app_config
from stratflow.data import load_csv
from stratflow.db.factory import create_db_store
from stratflow.gap_filling import create_gap_filler
from stratflow.market_scenarios import MARKET_CASES, generate_market_case
from stratflow.market_data import (MarketDataQuery, cache_market_data, create_market_data_provider,
                                market_query_from_prompt, parse_tickers, seed_market_demo,
                                tickers_from_prompt)
from stratflow.market_data.charts import build_market_chart
from stratflow.reporting import save_answer_reports
from stratflow.visualization.market_charts import save_market_chart
from stratflow.processor.index import create_document_index
from stratflow.processor.workflows import create_processor
from stratflow.services import create_anomaly_service, TimeSeriesConstructionService
from stratflow.services.multi_series import read_time_series_files
from stratflow.agents.templates import load_agent_templates, render_agent_prompt
from stratflow.services.anomaly import ANOMALY_METHODS
from stratflow.tools.documents import document_files
from stratflow.utils.paths import initialize_home, resolve_app_paths
from stratflow.utils.logging import configure_logging
from stratflow.monitoring.llm_trace import capture_trace


def main() -> None:
    parser = argparse.ArgumentParser(description="Financial time-series analytics")
    parser.add_argument("--config", help="YAML override on top of base/profile")
    parser.add_argument("--profile", choices=PROFILES, help="Configuration profile")
    parser.add_argument("--home", help="Override ~/stratflow for this invocation")
    parser.add_argument("--init-home", action="store_true",
                        help="Create ~/stratflow/data, reports, logs, uploads, documents and .env")
    parser.add_argument("--csv", help="Path to CSV with date and value columns")
    parser.add_argument("--demo-case", choices=MARKET_CASES, default="fx_spot")
    parser.add_argument("--date-col", default="date")
    parser.add_argument("--value-col", default="value")
    parser.add_argument("--detector", choices=ANOMALY_METHODS)
    parser.add_argument("--backend", choices=["numpy", "qdrant"])
    parser.add_argument("--ml-algorithm", choices=["isolation_forest", "lof"])
    parser.add_argument("--window", type=int)
    parser.add_argument("--contamination", type=float)
    parser.add_argument("--qdrant-url")
    parser.add_argument("--llm", action="store_true", help="Enable LLM explanation")
    parser.add_argument("--llm-model", help="LiteLLM model, e.g. ollama_chat/llama3.2")
    parser.add_argument("--provider", choices=["ollama", "openai", "anthropic", "azure", "deepseek", "github", "custom"])
    parser.add_argument("--list-models", action="store_true",
                        help="Explicitly refresh and show provider model list")
    parser.add_argument("--refresh-model-list", action="store_true",
                        help="Refresh cached chat and embedding model lists")
    parser.add_argument("--llm-api-base", help="LiteLLM provider URL")
    parser.add_argument("--llm-token-env", metavar="ENV_NAME",
                        help="Name of environment variable holding LLM token (not the token itself)")
    parser.add_argument("--embedding-token-env", metavar="ENV_NAME",
                        help="Environment variable holding embedding provider API key")
    parser.add_argument("--px-local-url", help="Existing local Px listener, e.g. http://127.0.0.1:3128")
    parser.add_argument("--px-upstream", help="Corporate upstream proxy HOST:PORT for Px startup")
    parser.add_argument("--px-autostart", action="store_true", help="Launch local Px if needed")
    parser.add_argument("--llm-client", choices=["standard", "batched", "budgeted", "single"],
                        help="Override model profile: standard (direct, no app call cap), batched, or budgeted")
    parser.add_argument("--llm-budget-max-calls", type=int,
                        help="Maximum hosted-model calls within one processor invocation")
    parser.add_argument("--llm-budget-max-segments", type=int,
                        help="Maximum evidence segments in bounded map/reduce")
    parser.add_argument("--llm-budget-interval", type=float,
                        help="Minimum seconds between provider calls")
    parser.add_argument("--llm-max-context-chars", type=int)
    parser.add_argument("--llm-batch-context-chars", type=int)
    parser.add_argument("--embedding-mode", choices=["numeric", "litellm"],
                        help="Vector anomaly encoding: default numeric; LiteLLM experimental")
    parser.add_argument("--embedding-model")
    parser.add_argument("--embedding-api-base")
    parser.add_argument("--gap-fill", action="store_true", help="Repair NaNs before detection")
    parser.add_argument("--gap-method", choices=GAP_METHODS)
    parser.add_argument("--allow-lookahead", action="store_true",
                        help="Permit retrospective methods that use future values")
    parser.add_argument("--db-path", help="Override SQLite file path from YAML")
    parser.add_argument("--series-id", help="Load existing series by ID from the database")
    parser.add_argument("--save-series", help="Save the original input under this ID")
    parser.add_argument("--list-series", action="store_true", help="List stored series and exit")
    parser.add_argument("--fill-only", action="store_true",
                        help="Run gap filling without anomaly detection")
    parser.add_argument("--ingest", action="append", metavar="FILE",
                        help="Index a PDF, DOCX, MD, TXT or CSV; repeat for multiple files")
    parser.add_argument("--ingest-dir", help="Batch index supported files in a directory")
    parser.add_argument("--document-type", help="Document category for --ingest / --ingest-dir")
    parser.add_argument("--document-scope", choices=["main", "reference"], default="main",
                        help="Keep comparison references outside the main index")
    parser.add_argument("--list-docs", action="store_true", help="List indexed RAG documents")
    parser.add_argument("--list-doc-types", action="store_true", help="List persisted document types")
    parser.add_argument("--add-doc-type", help="Add a persisted document type")
    parser.add_argument("--remove-doc-type", help="Remove an unused custom document type")
    parser.add_argument("--delete-doc", metavar="DOCUMENT_ID",
                        help="Remove exactly one indexed document by ID")
    parser.add_argument("--reindex-doc", action="append", metavar="DOCUMENT_ID",
                        help="Re-index a document using the current embedding model; repeatable")
    parser.add_argument("--assign-doc-type", metavar="DOCUMENT_TYPE",
                        help="Assign a type to IDs passed via --source-id")
    parser.add_argument("--ask", help="Run a grounded LLM workflow for this question")
    parser.add_argument("--template", help="Legacy prompt library key for --ask")
    parser.add_argument("--agent-template", help="Reusable Jinja agent template for --ask")
    parser.add_argument("--agent-values", default="{}",
                        help="JSON fields for --agent-template or --agent-custom")
    parser.add_argument("--agent-custom", help="Custom Jinja prompt for --ask")
    parser.add_argument("--llm-trace-output", type=Path,
                        help="Save this CLI LLM run's redacted ReAct trace as JSONL")
    parser.add_argument("--agent-react", action="store_true",
                        help="Use bounded ReAct evidence-gathering instead of one-pass planning")
    parser.add_argument("--processor", choices=["data_insights", "time_series"],
                        default="data_insights")
    parser.add_argument("--source-id", action="append", help="Restrict retrieval to document ID")
    parser.add_argument("--full-document-scan", action="store_true",
                        help="Bypass summary-first document shortlisting and search all eligible passages")
    parser.add_argument("--search-doc-type", action="append",
                        help="Filter main document retrieval by type; repeatable")
    parser.add_argument("--reference-id", help="Compare this separately indexed reference "
                        "against the selected main documents")
    parser.add_argument("--tickers", help="Comma-separated market symbols (e.g. AAPL,MSFT)")
    parser.add_argument("--market-provider", help="Local, Yahoo or registered market backend")
    parser.add_argument("--market-action", choices=["latest", "historical", "fundamentals"],
                        help="Query prices or fundamentals directly, or alongside --ask")
    parser.add_argument("--market-start", help="Historical start date YYYY-MM-DD")
    parser.add_argument("--market-end", help="Historical inclusive end date YYYY-MM-DD")
    parser.add_argument("--market-interval", choices=["1d", "1wk", "1mo"])
    parser.add_argument("--market-chart", choices=["auto", "none", "line", "pie"],
                        default="auto")
    parser.add_argument("--market-metric", choices=["market_cap", "total_revenue",
                                                    "sector_counts"], default="market_cap")
    parser.add_argument("--market-chart-output", type=Path,
                        help="Save a numeric line/pie chart as a PNG")
    parser.add_argument("--market-cache", action="store_true",
                        help="Explicitly persist retrieved market data into local SQLite")
    parser.add_argument("--market-seed-demo", action="store_true",
                        help="Populate four synthetic market symbols in offline local storage")
    parser.add_argument("--answer-report", choices=["docx", "pdf", "both"],
                        help="Export a generated --ask answer with evidence and graphs")
    parser.add_argument("--report-output", type=Path,
                        help="Base report path; .docx/.pdf added automatically")
    parser.add_argument("--rag-anomaly", action="store_true",
                        help="Run contextual historical-window RAG anomaly investigation")
    parser.add_argument("--rag-batch", type=Path, help="YAML file with RAG anomaly batch jobs")
    parser.add_argument("--anomaly-template", default="fx_spot",
                        help="Anomaly instruction library key")
    parser.add_argument("--proxy-csv", action="append", metavar="NAME=PATH",
                        help="Proxy index price CSV; repeat to form a weighted basket")
    parser.add_argument("--proxy-weight", action="append", metavar="NAME=WEIGHT",
                        help="Positive proxy basket weights; repeat per benchmark")
    parser.add_argument("--anomaly-prompt", help="Custom anomaly RAG instructions block or prose")
    parser.add_argument("--anomaly-prompt-file", type=Path)
    parser.add_argument("--rag-report-dir", type=Path)
    parser.add_argument("--list-agent-templates", action="store_true",
                        help="List reusable agent prompt templates and their parameters")
    parser.add_argument("--construct-csv", action="append", metavar="CSV",
                        help="Run multi-file time-series construction (repeat for multiple CSVs)")
    parser.add_argument("--construct-target", action="append",
                        help="Target asset column (repeat for multiple targets)")
    parser.add_argument("--construct-benchmark", action="append",
                        help="Related index/benchmark column (repeat to form basket)")
    parser.add_argument("--construct-method", choices=[*GAP_METHODS, "rl"],
                        default="forward_fill")
    parser.add_argument("--construct-anomaly", choices=["none", *ANOMALY_METHODS],
                        default="statistical")
    parser.add_argument("--construct-enable-rl", action="store_true")
    parser.add_argument("--construct-enable-rag", action="store_true")
    parser.add_argument("--construct-enable-llm", action="store_true")
    parser.add_argument("--construct-react", action="store_true")
    parser.add_argument("--construct-template", help="Shared agent template name")
    parser.add_argument("--construct-prompt", help="Custom instruction with {{ variable }} syntax")
    parser.add_argument("--construct-values", default="{}",
                        help='JSON variable values, e.g. {"asset":"EQ","start_date":"2026-01-01"}')
    parser.add_argument("--construct-output", type=Path,
                        help="Save constructed multi-asset CSV output")
    parser.add_argument("--list-anomaly-templates", action="store_true")
    parser.add_argument("--validate-synthetic-labels", action="store_true")
    parser.add_argument("--github-login", action="store_true",
                        help="Run LiteLLM GitHub Copilot OAuth device login once")
    args = parser.parse_args()
    if args.home:
        os.environ["STRATFLOW_HOME"] = str(Path(args.home).expanduser().resolve())
    if args.init_home:
        locations = initialize_home()
        print(json.dumps({"home": str(locations.home), "data": str(locations.data),
                          "reports": str(locations.reports), "env": str(locations.env_file)},
                         indent=2))
        return
    cfg = load_app_config(args.config, profile=args.profile)
    llm_token = None
    if args.llm_token_env:
        llm_token = os.environ.get(args.llm_token_env)
        if not llm_token:
            parser.error(f"Token environment variable {args.llm_token_env} is empty or missing")
    embedding_token = None
    if args.embedding_token_env:
        embedding_token = os.environ.get(args.embedding_token_env)
        if not embedding_token:
            parser.error(f"Embedding environment variable {args.embedding_token_env} is empty or missing")
        cfg = replace(cfg, embedding=replace(cfg.embedding, api_token=embedding_token))
    cfg = replace(cfg, llm=replace(
        cfg.llm,
        px_local_url=args.px_local_url or cfg.llm.px_local_url,
        px_upstream_proxy=args.px_upstream or cfg.llm.px_upstream_proxy,
        px_auto_start=args.px_autostart or cfg.llm.px_auto_start,
    ))
    configure_logging(cfg.logging)
    if args.github_login:
        from stratflow.clients.provider_auth import github_copilot_login
        result = github_copilot_login()
        print(json.dumps(result, indent=2))
        return
    db_cfg = replace(cfg.database, sqlite_path=args.db_path or cfg.database.sqlite_path)
    market_settings = replace(cfg.market_data,
                              provider=args.market_provider or cfg.market_data.provider)
    if args.answer_report and args.ask is None:
        parser.error("--answer-report requires --ask")
    if args.llm_trace_output and args.ask is None:
        parser.error("--llm-trace-output requires --ask")
    if args.market_seed_demo:
        with create_db_store(db_cfg) as store:
            seed_market_demo(store)
        print(json.dumps({"seeded": ["ALFA", "BETA", "GAMMA", "DEMOIDX"],
                          "source": "synthetic/local"}, indent=2))
        return
    if args.market_action and args.ask is None:
        if not args.tickers:
            parser.error("--market-action requires --tickers")
        query = MarketDataQuery(
            action=args.market_action,
            tickers=parse_tickers(args.tickers, limit=market_settings.max_tickers),
            provider=market_settings.provider, start=args.market_start,
            end=args.market_end, interval=args.market_interval or market_settings.default_interval,
            chart=args.market_chart, metric=args.market_metric,
        )
        if query.start and query.end and (pd.Timestamp(query.end) - pd.Timestamp(query.start)).days > (
                market_settings.max_history_days):
            parser.error("Market history exceeds configured max_history_days")
        with create_market_data_provider(market_settings, db_cfg) as service:
            if query.action == "latest":
                dataset = service.latest(query.tickers)
            elif query.action == "historical":
                dataset = service.historical(query.tickers, start=query.start,
                                             end=query.end, interval=query.interval)
            else:
                dataset = service.fundamentals(query.tickers)
        if args.market_cache:
            with create_db_store(db_cfg) as store:
                cache_market_data(store, dataset)
        chart = build_market_chart(dataset, query, "")
        output = save_market_chart(chart, args.market_chart_output) if (
            chart is not None and args.market_chart_output) else None
        print(json.dumps({"provider": dataset.provider, "action": dataset.action,
                          "rows": dataset.records(), "warnings": dataset.warnings,
                          "chart": str(output) if output else None}, indent=2))
        return
    if args.list_agent_templates:
        library = load_agent_templates(cfg.agent_templates)
        print(json.dumps({key: {"title": item.title, "scope": item.scope,
                                "variables": list(item.variables)}
                          for key, item in library.items()}, indent=2))
        return
    if args.construct_csv:
        if args.construct_prompt and args.construct_template:
            parser.error("Choose either --construct-template or --construct-prompt")
        from stratflow.services.multi_series import read_time_series_files
        from stratflow.agents.templates import render_agent_prompt
        collection = read_time_series_files(
            [(Path(path).name, Path(path).read_bytes()) for path in args.construct_csv],
            date_column=args.date_col, value_column=args.value_col,
            join=cfg.construction.multi_series_join,
        )
        try:
            substitutions = json.loads(args.construct_values)
            if not isinstance(substitutions, dict):
                raise ValueError("Template inputs must be a JSON object")
        except (ValueError, TypeError) as exc:
            parser.error(f"Invalid --construct-values: {exc}")
        needs_llm = args.construct_enable_llm or args.construct_react
        llm_settings = (configure_llm(cfg.llm, provider=args.provider,
                                      model=args.llm_model, api_base=args.llm_api_base, api_token=llm_token)
                        if needs_llm else cfg.llm)
        settings = replace(cfg, llm=llm_settings, construction=replace(
            cfg.construction,
            rl_enabled=cfg.construction.rl_enabled or args.construct_enable_rl,
            rag_anomaly_enabled=cfg.construction.rag_anomaly_enabled or args.construct_enable_rag,
            llm_context_enabled=cfg.construction.llm_context_enabled or needs_llm,
            react_enabled=cfg.construction.react_enabled or args.construct_react,
        ))
        targets = args.construct_target or list(collection.assets)
        for name in targets:
            if name not in collection.assets:
                parser.error(f"Unknown --construct-target: {name}")
        for name in args.construct_benchmark or []:
            if name not in collection.assets:
                parser.error(f"Unknown --construct-benchmark: {name}")
        contextual = (bool(args.construct_template) or args.construct_prompt is not None)
        results = {}
        service = TimeSeriesConstructionService(settings)
        for name in targets:
            variables = dict(substitutions)
            variables.setdefault("asset", name)
            variables.setdefault("start_date", collection.frame.index.min().date().isoformat())
            variables.setdefault("end_date", collection.frame.index.max().date().isoformat())
            prompt = render_agent_prompt(
                template=args.construct_template, custom=args.construct_prompt,
                values=variables, scope="time_series", settings=settings.agent_templates,
            ) if contextual else None
            related = collection.frame[args.construct_benchmark].drop(
                columns=[name], errors="ignore") if args.construct_benchmark else None
            template_tools = (load_agent_templates(settings.agent_templates,
                               scope="time_series")[args.construct_template].tools
                              if args.construct_template else None)
            results[name] = service.run(
                collection.frame[name].rename(name), gap_method=args.construct_method,
                anomaly_method=args.construct_anomaly if args.construct_anomaly != "none" else None,
                proxies=related, context_prompt=prompt,
                context_tools=template_tools,
            )
        output = args.construct_output or (resolve_app_paths(create=True).reports /
                                          "constructed_series.csv")
        output.parent.mkdir(parents=True, exist_ok=True)
        pd.concat({name: value.repaired for name, value in results.items()}, axis=1).to_csv(
            output, index_label="date")
        print(json.dumps({"output": str(output), "assets": targets,
                          "results": {name: {"metrics": result.metrics,
                                             "context": result.context.text if result.context else None}
                                      for name, result in results.items()}}, indent=2, default=str))
        return
    if args.list_anomaly_templates:
        templates = load_instruction_library()
        print(json.dumps({key: {"title": template.title,
                                "parameters": template.parameters.__dict__}
                          for key, template in templates.items()}, indent=2))
        return
    if args.rag_anomaly or args.rag_batch:
        if args.rag_batch:
            jobs = read_jobs(args.rag_batch)
        else:
            if args.anomaly_prompt and args.anomaly_prompt_file:
                parser.error("Choose either --anomaly-prompt or --anomaly-prompt-file")
            source, value = (("series_id", args.series_id) if args.series_id else
                             ("csv", args.csv) if args.csv else
                             ("demo_case", "equity_proxy" if
                              load_instruction_library()[args.anomaly_template].parameters.proxy_mode
                              != "none" else args.demo_case))
            instructions = (args.anomaly_prompt_file.read_text(encoding="utf-8")
                            if args.anomaly_prompt_file else args.anomaly_prompt or "")
            jobs = [{"id": "anomaly_rag", "template": args.anomaly_template,
                     "instructions": instructions, source: value,
                     "validate_synthetic_labels": args.validate_synthetic_labels}]
            if args.window is not None:
                jobs[0]["parameters"] = {"window_size": args.window}
            if args.proxy_csv:
                items = [pair.split("=", 1) for pair in args.proxy_csv]
                if any(len(pair) != 2 or not all(pair) for pair in items):
                    parser.error("--proxy-csv must have NAME=PATH format")
                jobs[0]["proxy_csvs"] = dict(items)
            if args.proxy_weight:
                weights = parse_proxy_weights(",".join(args.proxy_weight))
                jobs[0].setdefault("parameters", {})["proxy_weights"] = ",".join(
                    f"{key}={value}" for key, value in weights.items())
        if args.llm:
            cfg = replace(cfg, llm=configure_llm(cfg.llm, provider=args.provider,
                                                 model=args.llm_model, api_base=args.llm_api_base, api_token=llm_token))
        report_dir = args.rag_report_dir or resolve_app_paths().reports / "anomaly_rag"
        results = run_batch(jobs, replace(cfg, database=db_cfg), output_dir=report_dir,
                            use_llm=args.llm)
        print(json.dumps(results, indent=2))
        if results["failures"]:
            raise SystemExit(1)
        return
    if args.list_models:
        from stratflow.clients.model_catalog import (discover_chat_models,
                                                     embedding_models)
        provider = args.provider or cfg.llm.provider
        chat = discover_chat_models(provider, args.llm_api_base or cfg.llm.api_base,
                                    llm_token, cfg.llm, refresh=True)
        embeddings = embedding_models(provider, cfg.embedding,
                                      args.llm_api_base or cfg.embedding.api_base,
                                      llm_token, refresh=True)
        print(json.dumps({"chat": chat, "embedding": embeddings}, indent=2))
        return
    if args.refresh_model_list:
        from stratflow.clients.model_catalog import discover_chat_models, embedding_models
        provider = args.provider or cfg.llm.provider
        discover_chat_models(provider, args.llm_api_base or cfg.llm.api_base,
                             llm_token, cfg.llm, refresh=True)
        embedding_models(provider, cfg.embedding,
                         args.llm_api_base or cfg.embedding.api_base,
                         llm_token, refresh=True)
        return

    if (args.list_docs or args.delete_doc or args.ingest or args.ingest_dir or args.ask
            or args.list_doc_types or args.add_doc_type or args.remove_doc_type
            or args.reindex_doc or args.assign_doc_type):
        embedding_model = args.embedding_model or cfg.embedding.model
        embedding_settings = replace(
            cfg.embedding, model=embedding_model,
            api_base=args.embedding_api_base or cfg.embedding.api_base,
        )
        with create_document_index(cfg.rag) as index:
            if args.list_doc_types:
                print(json.dumps(index.list_document_types(), indent=2))
                return
            if args.add_doc_type:
                print(json.dumps({"added": index.add_document_type(args.add_doc_type)}))
                return
            if args.remove_doc_type:
                print(json.dumps({"removed": index.delete_document_type(args.remove_doc_type)}))
                return
            if args.list_docs:
                print(json.dumps(index.list_documents(), indent=2))
                return
            if args.delete_doc:
                print(json.dumps({"removed": index.delete_document(args.delete_doc)}, indent=2))
                return
            if args.assign_doc_type:
                if not args.source_id:
                    parser.error("--assign-doc-type requires one or more --source-id values")
                changed = index.set_document_type(args.source_id, args.assign_doc_type)
                print(json.dumps({"updated": changed}, indent=2))
                return
            if args.reindex_doc:
                embed = create_embedding_client(embedding_settings)
                results = index.reindex_documents(args.reindex_doc, embed,
                                                   embedding_model=embedding_model)
                print(json.dumps(results, indent=2))
                if any(row["status"] == "failed" for row in results):
                    raise SystemExit(1)
                return
            if args.ingest or args.ingest_dir:
                if args.document_scope == "reference" and args.document_type not in (
                    None, "Reference Document",
                ):
                    parser.error("Comparison references must have type 'Reference Document'")
                paths = [Path(path) for path in args.ingest or []]
                if args.ingest_dir:
                    paths.extend(document_files(args.ingest_dir))
                embed = create_embedding_client(embedding_settings)
                indexed = [index.ingest(path.name, path.read_bytes(), embed,
                                        embedding_model=embedding_model,
                                        document_type=args.document_type,
                                        scope=args.document_scope) for path in paths]
                print(json.dumps(indexed, indent=2))
                return
            if args.ask is not None:
                if args.agent_template and args.agent_custom:
                    parser.error("Choose --agent-template or --agent-custom")
                if args.agent_template and args.template:
                    parser.error("Choose --agent-template or legacy --template")
                agent_tool_names = None
                prompt = args.ask
                if args.agent_template or args.agent_custom is not None:
                    try:
                        variables = json.loads(args.agent_values)
                        if not isinstance(variables, dict):
                            raise ValueError("Variables must be a JSON object")
                        prompt = render_agent_prompt(
                            template=args.agent_template, custom=args.agent_custom,
                            values=variables, scope=args.processor,
                            settings=cfg.agent_templates,
                        )
                        if args.agent_template:
                            agent_tool_names = load_agent_templates(
                                cfg.agent_templates, scope=args.processor)[args.agent_template].tools
                    except (ValueError, KeyError, TypeError) as exc:
                        parser.error(f"Invalid agent template/variables: {exc}")
                llm = configure_llm(cfg.llm, provider=args.provider,
                                    model=args.llm_model, api_base=args.llm_api_base, api_token=llm_token)
                llm = replace(llm,
                              mode=args.llm_client or llm.mode,
                              budget_max_calls=(args.llm_budget_max_calls
                                                if args.llm_budget_max_calls is not None
                                                else llm.budget_max_calls),
                              budget_max_segments=(args.llm_budget_max_segments
                                                   if args.llm_budget_max_segments is not None
                                                   else llm.budget_max_segments),
                              budget_min_interval_seconds=(args.llm_budget_interval
                                                           if args.llm_budget_interval is not None
                                                           else llm.budget_min_interval_seconds))
                settings = replace(cfg, llm=llm, embedding=embedding_settings,
                                   market_data=market_settings,
                                   database=db_cfg,
                                   rag=replace(cfg.rag, retrieval_mode=(
                                       "full_scan" if args.full_document_scan
                                       else cfg.rag.retrieval_mode)))
                market_query = None
                if args.tickers or args.market_action:
                    inferred = market_query_from_prompt(
                        prompt, provider=market_settings.provider,
                        interval=args.market_interval or market_settings.default_interval)
                    symbols = (parse_tickers(args.tickers,
                                            limit=market_settings.max_tickers)
                               if args.tickers else tickers_from_prompt(prompt))
                    if not symbols:
                        parser.error("Supply tickers through --tickers or $SYMBOL in --ask")
                    market_query = MarketDataQuery(
                        action=args.market_action or (inferred.action if inferred else "latest"),
                        tickers=symbols,
                        provider=market_settings.provider, start=args.market_start,
                        end=args.market_end,
                        interval=args.market_interval or market_settings.default_interval,
                        chart=args.market_chart, metric=args.market_metric,
                    )
                from stratflow.clients.context import LLMContext
                llm_context = LLMContext(settings, origin="cli", activation_confirmed=True)
                with llm_context, capture_trace("cli_data_insights") as trace:
                    with create_processor(args.processor, llm_context, index=index) as worker:
                        result = worker.run(prompt, template=args.template,
                                            document_ids=args.source_id,
                                            document_types=args.search_doc_type,
                                            reference_document_id=args.reference_id,
                                            series_id=args.series_id,
                                            market_query=market_query,
                                            allowed_tools=agent_tool_names or None,
                                            use_react=args.agent_react,
                                            max_agent_steps=cfg.construction.max_agent_steps)
                if args.llm_trace_output:
                    destination = args.llm_trace_output.expanduser()
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_text(trace.to_jsonl(), encoding="utf-8")
                reports = []
                if args.answer_report:
                    base = args.report_output or (resolve_app_paths(create=True).reports / (
                        "data_insights_answer_" + datetime.now(UTC).strftime("%Y%m%d_%H%M%S")))
                    reports = save_answer_reports(result, args.ask, destination=base,
                                                  format=args.answer_report)
                chart_paths = []
                if args.market_chart_output:
                    for number, chart in enumerate(result.charts):
                        target = args.market_chart_output
                        if number:
                            target = target.with_name(target.stem + f"_{number}" + target.suffix)
                        chart_paths.append(save_market_chart(chart, target))
                print(json.dumps({"answer": result.answer, "processor": result.processor,
                                  "model": result.model, "tools": result.tools,
                                  "sources": [source.citation for source in result.sources],
                                  "market_data": [{"provider": data.provider,
                                                   "action": data.action,
                                                   "rows": data.records()[:100],
                                                   "total_rows": len(data.frame)}
                                                  for data in result.market_data],
                                  "charts": [str(path) for path in chart_paths],
                                  "reports": [str(path) for path in reports]},
                                 indent=2))
                return
    if args.list_series:
        with create_db_store(db_cfg) as store:
            print(json.dumps(store.list_series(), indent=2))
        return

    enabled = (args.gap_fill or args.gap_method is not None
               or cfg.gap_filling.enabled or cfg.anomaly.gap_fill_enabled)
    settings = replace(
        cfg.anomaly,
        detector=(args.detector if args.detector in ("statistical", "vector", "ml")
                  else cfg.anomaly.detector),
        vector_backend=args.backend or cfg.anomaly.vector_backend,
        ml_algorithm=args.ml_algorithm or cfg.anomaly.ml_algorithm,
        window_size=args.window if args.window is not None else cfg.anomaly.window_size,
        contamination=(args.contamination if args.contamination is not None
                       else cfg.anomaly.contamination),
        qdrant_url=args.qdrant_url or cfg.anomaly.qdrant_url,
        llm_enabled=(args.llm or cfg.llm.enabled or cfg.anomaly.llm_enabled),
        llm_model=args.llm_model or cfg.llm.model,
        llm_api_base=args.llm_api_base or cfg.llm.api_base,
        llm_client_mode=args.llm_client or cfg.llm.mode,
        llm_max_context_chars=(args.llm_max_context_chars or cfg.llm.max_context_chars),
        llm_batch_context_chars=(args.llm_batch_context_chars or cfg.llm.batch_context_chars),
        gap_fill_enabled=enabled,
        gap_method=args.gap_method or cfg.gap_filling.method,
        gap_allow_lookahead=(args.allow_lookahead or cfg.gap_filling.allow_lookahead),
        vector_embedding_mode=args.embedding_mode or cfg.anomaly.vector_embedding_mode,
        embedding_model=args.embedding_model or cfg.embedding.model,
        embedding_api_base=args.embedding_api_base or cfg.embedding.api_base,
    )

    if args.series_id:
        with create_db_store(db_cfg) as store:
            series = store.select_series(args.series_id)
        if series.empty:
            parser.error(f"No stored data for series ID {args.series_id!r}")
    elif args.csv:
        series = load_csv(args.csv, args.date_col, args.value_col,
                          allow_missing=enabled or args.fill_only)
    elif args.detector == "proxy_rag":
        scenario = generate_equity_proxy_case()
        series = scenario.target
    else:
        series = generate_market_case(args.demo_case).observations

    series_name = args.save_series or args.series_id or (
        Path(args.csv).stem if args.csv else args.demo_case
    )
    if args.save_series:
        with create_db_store(db_cfg) as store:
            store.upsert_series(series_name, series)
            store.record_operation(series_name, "ingest", {"observations": len(series)})

    if args.fill_only:
        filler = create_gap_filler(replace(
            cfg.gap_filling, enabled=True, method=settings.gap_method,
            allow_lookahead=settings.gap_allow_lookahead,
        ))
        filled = filler.fill(series)
        print(json.dumps({"method": filled.method, "causal": filled.causal,
                          "filled": filled.n_filled,
                          "unresolved": filled.n_unresolved}, indent=2))
        if args.save_series:
            with create_db_store(db_cfg) as store:
                store.upsert_series(series_name + "_filled", filled.filled)
                store.record_operation(series_name, "gap_fill", {
                    "method": filled.method, "n_filled": filled.n_filled,
                })
        return

    chosen = args.detector or cfg.anomaly.detector
    proxies = None
    if chosen == "proxy_rag":
        if args.proxy_csv:
            items = [entry.split("=", 1) for entry in args.proxy_csv]
            if any(len(pair) != 2 or not all(pair) for pair in items):
                parser.error("--proxy-csv requires NAME=PATH")
            proxies = pd.concat({name: load_csv(path, args.date_col, args.value_col)
                                 for name, path in items}, axis=1)
        elif not args.csv and not args.series_id:
            proxies = generate_equity_proxy_case().proxies
        else:
            parser.error("--detector proxy_rag requires --proxy-csv NAME=PATH inputs")
    template = None
    instruction = None
    if chosen in ("rag", "proxy_rag"):
        template = args.anomaly_template
        if chosen == "proxy_rag" and template == "fx_spot":
            template = "equity_proxy_basket"
        library = load_instruction_library()
        if template not in library:
            parser.error(f"Unknown anomaly instruction template: {template}")
        instruction = library[template].parameters
        if args.window:
            instruction = replace(instruction, window_size=args.window)
        if args.proxy_weight:
            weights = parse_proxy_weights(",".join(args.proxy_weight))
            instruction = replace(instruction, proxy_weights=",".join(
                f"{name}={weight}" for name, weight in weights.items()))
        if chosen == "proxy_rag" and proxies is not None and not args.proxy_csv:
            # Synthetic demo supplies all three indexes; select only those
            # named in a single-index template instead of silently broadening it.
            names = list(parse_proxy_weights(instruction.proxy_weights))
            if names:
                proxies = proxies[names]
    service = create_anomaly_service(chosen, replace(cfg, anomaly=settings),
                                     template=template, instruction=instruction)
    report = service.analyze(series, proxies=proxies)
    print(json.dumps(report.summary, indent=2))
    print("\n" + report.explanation)
    if args.save_series:
        with create_db_store(db_cfg) as store:
            store.record_operation(series_name, "anomaly_analysis", report.summary)


if __name__ == "__main__":
    main()
