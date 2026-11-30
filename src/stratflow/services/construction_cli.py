"""Staged, resumable headless construction CLI; same services as UI and notebooks.

Use `stratflow_construct --help` for global options and
`stratflow_construct start --help` for asset/prompt and source controls.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
import json
from pathlib import Path

from stratflow.clients.models import configure_llm
from stratflow.config import GAP_METHODS, load_app_config
from stratflow.services.construction_prompts import ASSET_CLASSES, ConstructionPlan
from stratflow.clients.context import LLMContext
from stratflow.services.construction_orchestrator import ConstructionOrchestrator
from stratflow.services.multi_series import read_time_series_files


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="StratFlow three-mode, two-approval time-series construction")
    p.add_argument("--profile", choices=["dev", "data", "uat", "prod"], default="dev")
    p.add_argument("--provider", help="LiteLLM provider override")
    p.add_argument("--model", help="LiteLLM model identifier")
    p.add_argument("--embedding-provider", choices=("ollama", "openai", "azure", "github", "custom"))
    p.add_argument("--embedding-model", help="Exact LiteLLM embedding model or deployment route")
    p.add_argument("--embedding-endpoint", help="API base for the embedding provider")
    p.add_argument("--client", choices=["standard", "batched", "budgeted"])
    p.add_argument("--llm", action="store_true", help="Backwards-compatible alias: enable LLM calls")
    commands = p.add_subparsers(dest="command", required=True)
    commands.add_parser("list-prompts", help="List YAML-defined asset playbooks")
    commands.add_parser("list-runs", help="List persisted runs with dates, IDs and stages")
    start = commands.add_parser("start", help="Load vendors and screen for data quality")
    start.add_argument("--asset", required=True)
    start.add_argument("--description", default="", help="Optional workflow purpose or review context")
    start.add_argument("--asset-class", choices=ASSET_CLASSES, default="EQUITY")
    start.add_argument("--mode", choices=["deterministic", "llm", "rl"], default="deterministic")
    start.add_argument("--agent", default="anomaly_detection")
    start.add_argument("--file", action="append", required=True, metavar="SOURCE=PATH")
    start.add_argument("--detector", choices=["statistical", "ml", "vector", "rag"])
    start.add_argument("--prompt-id", help="Key from llm_config/prompts.yaml construction section")
    start.add_argument("--prompt", default="", help="Custom plain-text instructions; do not include market data")
    start.add_argument("--params-json", default="{}", help="Template variables as JSON, e.g. '{\"asset\":\"EQUITY\"}'")
    start.add_argument("--selection-goal", choices=["quality", "fewest_gaps", "stability"])
    start.add_argument("--source-count", type=int)
    start.add_argument("--advise", action="store_true", help="Record a stage-1 suggestion after screening")
    advise = commands.add_parser("advise", help="Read-only policy/model advice; no approval")
    advise.add_argument("run_id")
    advise.add_argument("--stage", choices=["source_selection", "gap_filling"], required=True)
    source = commands.add_parser("approve-sources", help="Gate 1: human-approved fallback priority")
    source.add_argument("run_id")
    source.add_argument("--sources", nargs="+", required=True)
    source.add_argument("--actor", required=True)
    source.add_argument("--comment", default="")
    proxy = commands.add_parser("attach-proxy", help="Persist a separate, uploaded proxy CSV")
    proxy.add_argument("run_id")
    proxy.add_argument("--file", required=True)
    proxy.add_argument("--name", default="custom_proxy")
    proxy.add_argument("--actor", default="analyst")
    propose = commands.add_parser("propose", help="Prepare a numeric repair, still requiring Gate 2")
    propose.add_argument("run_id")
    propose.add_argument("--method", choices=[*GAP_METHODS, "rl"], default="forward_fill")
    propose.add_argument("--allow-lookahead", action="store_true")
    propose.add_argument("--post-detector", choices=["statistical", "ml", "vector", "rag"])
    final = commands.add_parser("review-final", help="Gate 2: approve/reject prepared repair")
    final.add_argument("run_id")
    final.add_argument("--actor", required=True)
    final.add_argument("--reject", action="store_true")
    final.add_argument("--comment", default="")
    status = commands.add_parser("status", help="Detailed persisted state and audit events")
    status.add_argument("run_id")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    config = load_app_config(profile=args.profile)
    if args.embedding_provider or args.embedding_model or args.embedding_endpoint:
        old = config.embedding
        previous = old.credential_provider or old.model.split("/")[0]
        provider = args.embedding_provider or previous
        if provider != previous and not args.embedding_model:
            raise ValueError("Select --embedding-model when switching embedding providers")
        config = replace(config, embedding=replace(old, credential_provider=provider,
            model=args.embedding_model or old.model,
            api_base=args.embedding_endpoint or (old.api_base if provider == previous else None),
            api_token=old.api_token if provider == previous else None))
    if args.provider or args.model:
        settings = configure_llm(config.llm, provider=args.provider, model=args.model)
    else:
        settings = config.llm
    if args.client:
        settings = replace(settings, mode=args.client)
    mode = getattr(args, "mode", "deterministic")
    if args.llm:
        mode = "llm" if args.command == "start" else mode
    config = replace(config,
        llm=replace(settings, enabled=mode == "llm" or (args.command == "advise" and args.llm)),
        construction=replace(config.construction,
            llm_context_enabled=mode == "llm" or (args.command == "advise" and args.llm)))
    llm_context = LLMContext(config, origin="cli", activation_confirmed=True)
    with llm_context, ConstructionOrchestrator(llm_context) as worker:
        service = worker.service
        if args.command == "list-prompts":
            print(json.dumps({key: {"title": p.template.title, "asset_classes": p.asset_classes,
                                    "plan": p.plan.as_dict(), "variables": p.template.variables}
                              for key, p in worker.prompt_library().items()}, indent=2))
        elif args.command == "list-runs":
            print(json.dumps(service.list_runs(), indent=2))
        elif args.command == "start":
            files = []
            for definition in args.file:
                if "=" not in definition:
                    raise ValueError("--file must be SOURCE=path.csv")
                source, path = definition.split("=", 1)
                if not source.strip():
                    raise ValueError("Source name must not be empty")
                files.append((source.strip() + ".csv", Path(path).read_bytes()))
            frame = read_time_series_files(files).frame
            variables = json.loads(args.params_json)
            if not isinstance(variables, dict):
                raise ValueError("--params-json must be an object")
            chosen = worker.prompt_library().get(args.prompt_id) if args.prompt_id else None
            defaults = chosen.plan if chosen else ConstructionPlan()
            plan = ConstructionPlan(
                selection_goal=args.selection_goal or defaults.selection_goal,
                source_count=args.source_count or defaults.source_count,
                anomaly_method=args.detector or defaults.anomaly_method,
                gap_method=defaults.gap_method, require_proxy=defaults.require_proxy)
            run_id = worker.start(args.asset, {c: frame[c] for c in frame.columns},
                mode=mode, asset_class=args.asset_class, agent_id=args.agent,
                prompt_id=args.prompt_id or "", prompt_values=variables,
                custom_instruction=args.prompt, plan=plan, anomaly_method=args.detector,
                description=args.description)
            if args.advise:
                reply = worker.advise(run_id, "source_selection")
                print(json.dumps(vars(reply), default=str))
            print(json.dumps({"run_id": run_id, "stage": service.get(run_id)["stage"], "mode": mode}))
        elif args.command == "advise":
            run = service.get(args.run_id)
            if run["state"].get("workflow_mode") == "llm":
                service.config = replace(service.config, llm=replace(config.llm, enabled=True),
                    construction=replace(service.config.construction, llm_context_enabled=True))
            print(json.dumps(vars(worker.advise(args.run_id, args.stage)), default=str, indent=2))
        elif args.command == "approve-sources":
            worker.approve_sources(args.run_id, args.sources, actor=args.actor, comment=args.comment)
            selected = service.store.select_series(service.get(args.run_id)["state"]["merged_series_id"])
            print(json.dumps({"stage": service.get(args.run_id)["stage"],
                              "observations": len(selected), "missing": int(selected.isna().sum())}))
        elif args.command == "attach-proxy":
            frame = read_time_series_files([(args.name + ".csv", Path(args.file).read_bytes())]).frame
            if frame.shape[1] != 1:
                raise ValueError("Proxy CSV must contain exactly one time series")
            print(worker.attach_proxy(args.run_id, frame.iloc[:, 0], name=args.name, actor=args.actor))
        elif args.command == "propose":
            outcome = worker.build_candidate(args.run_id, method=args.method,
                allow_lookahead=args.allow_lookahead, anomaly_method=args.post_detector)
            print(json.dumps(outcome, indent=2))
        elif args.command == "review-final":
            output = worker.review_final(args.run_id, approve=not args.reject,
                                          actor=args.actor, comment=args.comment)
            print(json.dumps({"stage": service.get(args.run_id)["stage"], "output": output}))
        elif args.command == "status":
            run = service.get(args.run_id)
            run["reasoning"] = service.store.get_construction_reasoning(args.run_id)
            print(json.dumps(run, default=str, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
