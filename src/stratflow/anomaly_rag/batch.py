"""Batch CLI and callable batch executor for anomaly-RAG instruction templates."""

import argparse
import json
import os
import re
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from stratflow.anomaly_rag.proxies import ProxyAnomalyRAGProcessor, generate_equity_proxy_case
from stratflow.clients import configure_llm
from stratflow.config import PROFILES, AppConfig, load_app_config
from stratflow.data import load_csv
from stratflow.db.factory import create_db_store
from stratflow.market_scenarios import MARKET_CASES, generate_market_case
from stratflow.utils.paths import resolve_app_paths

from .datasets import hourly_contextual_sample
from .instructions import (
    AnomalyInstruction,
    load_instruction_library,
    parse_instruction_block,
    parse_proxy_weights,
)
from .workflow import AnomalyRAGReport, create_anomaly_rag_processor

_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")
_DEMO_DEFAULTS = {"hourly_contextual": "hourly_contextual", "fx_spot": "fx_spot",
                  "fx_volatility": "fx_vol", "equity_prices": "equity",
                  "equity_volatility": "equity_vol", "bond_prices": "bond",
                  "equity_proxy_index": "equity_proxy",
                  "equity_proxy_basket": "equity_proxy"}


@dataclass(frozen=True)
class BatchOutcome:
    identifier: str
    template: str
    report: AnomalyRAGReport


def read_jobs(path: str | Path) -> list[dict[str, Any]]:
    """Read jobs from YAML without interpreting arbitrary Python expressions."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("jobs"), list):
        raise TypeError("Batch YAML must contain a jobs: list")
    jobs = raw["jobs"]
    if not jobs or len(jobs) > 100 or not all(isinstance(item, dict) for item in jobs):
        raise ValueError("Batch must contain between 1 and 100 job mappings")
    return jobs


def resolve_instruction(job: dict[str, Any], *, library=None) -> AnomalyInstruction:
    templates = library or load_instruction_library()
    name = str(job.get("template", "hourly_contextual"))
    if name not in templates:
        raise ValueError(f"Unknown anomaly template: {name}")
    base = templates[name].parameters
    edits = job.get("instructions", "")
    if not isinstance(edits, str):
        raise TypeError("instructions must be a parameter block or plain text")
    parameters = parse_instruction_block(edits, base=base)
    overrides = job.get("parameters", {})
    if not isinstance(overrides, dict):
        raise TypeError("parameters must be a mapping")
    if overrides:
        allowed = set(AnomalyInstruction.__dataclass_fields__) - {"instruction"}
        unknown = set(overrides) - allowed
        if unknown:
            raise ValueError(f"Unsupported parameter override(s): {sorted(unknown)}")
        parameters = replace(parameters, **overrides)
    return parameters


def load_job_series(job: dict[str, Any], cfg: AppConfig,
                    *, dashboard_upload_root: Path | None = None,
                    ) -> tuple[Any, list]:
    """Exactly one input source: seeded demo, explicit CSV, or stored series."""
    keys = [key for key in ("demo_case", "csv", "series_id") if key in job]
    if len(keys) != 1:
        raise ValueError("Each batch job must specify exactly one of demo_case/csv/series_id")
    if keys[0] == "demo_case":
        kind = str(job["demo_case"])
        size = int(job.get("n", 1200 if kind == "hourly_contextual" else 600))
        if size > 10000:
            raise ValueError("Demo sample size limited to 10,000 observations")
        if kind == "hourly_contextual":
            return hourly_contextual_sample(n=size)
        if kind == "equity_proxy":
            scenario = generate_equity_proxy_case(n=size)
            return scenario.target, list(scenario.injected_timestamps)
        if kind not in MARKET_CASES:
            raise ValueError(f"Unknown market demo case: {kind}")
        case = generate_market_case(kind, n=size)
        return case.observations, list(case.injected_timestamps)
    if keys[0] == "csv":
        path = Path(str(job["csv"])).expanduser().resolve()
        if dashboard_upload_root and not path.is_relative_to(dashboard_upload_root.resolve()):
            raise ValueError("Dashboard CSV inputs must be inside the managed uploads folder")
        if dashboard_upload_root and path.stat().st_size > 15 * 1024 * 1024:
            raise ValueError("Dashboard batch CSV is limited to 15 MB")
        return load_csv(path, str(job.get("date_col", "date")),
                        str(job.get("value_col", "value"))), []
    with create_db_store(cfg.database) as store:
        series = store.select_series(str(job["series_id"]))
    if series.empty:
        raise ValueError(f"No stored data for series {job['series_id']!r}")
    return series, []


def load_job_proxies(job: dict[str, Any], cfg: AppConfig,
                     *, dashboard_upload_root: Path | None = None) -> pd.DataFrame:
    """Load independent level-price series, with no silent date alignment."""
    if job.get("demo_case") == "equity_proxy":
        demo = generate_equity_proxy_case(n=int(job.get("n", 600)))
        requested = job.get("proxy_names", list(demo.proxies.columns))
        if not isinstance(requested, list) or not requested or len(set(requested)) != len(requested):
            raise ValueError("proxy_names must contain unique index names")
        if set(requested) - set(demo.proxies):
            raise ValueError("Unknown proxy index in synthetic dataset")
        return demo.proxies[requested]
    paths = job.get("proxy_csvs", {})
    ids = job.get("proxy_series_ids", {})
    if bool(paths) == bool(ids):
        raise ValueError("Specify one of proxy_csvs or proxy_series_ids for proxy RAG")
    if not isinstance(paths, dict) or not isinstance(ids, dict):
        raise TypeError("Proxy sources must map proxy names to CSV paths or series IDs")
    selected = paths or ids
    if not 1 <= len(selected) <= 12:
        raise ValueError("Provide 1-12 proxy series")
    out = {}
    for name, location in selected.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][\w-]{0,49}", name):
            raise ValueError("Invalid proxy name")
        if paths:
            path = Path(str(location)).expanduser().resolve()
            if dashboard_upload_root and not path.is_relative_to(dashboard_upload_root.resolve()):
                raise ValueError("Dashboard proxy CSV inputs must be inside managed uploads")
            if dashboard_upload_root and path.stat().st_size > 15 * 1024 * 1024:
                raise ValueError("Dashboard proxy CSV is limited to 15 MB")
            out[name] = load_csv(path, str(job.get("date_col", "date")),
                                 str(job.get("value_col", "value")))
        else:
            with create_db_store(cfg.database) as store:
                out[name] = store.select_series(str(location))
            if out[name].empty:
                raise ValueError(f"Missing stored proxy series {location!r}")
    return pd.concat(out, axis=1)


def run_job(job: dict[str, Any], cfg: AppConfig, *, use_llm: bool = False,
            dashboard_upload_root: Path | None = None) -> BatchOutcome:
    identifier = str(job.get("id", job.get("template", "custom")))
    if not _ID.fullmatch(identifier):
        raise ValueError("Job ID must use letters, digits, underscores or hyphens")
    parameters = resolve_instruction(job)
    series, known_labels = load_job_series(job, cfg, dashboard_upload_root=dashboard_upload_root)
    labels = known_labels if bool(job.get("validate_synthetic_labels", False)) else None
    if parameters.proxy_mode != "none":
        requested = list(parse_proxy_weights(parameters.proxy_weights))
        source_job = {**job, "proxy_names": job.get("proxy_names", requested or
                                                     (["SP500"] if parameters.proxy_mode == "single"
                                                      else ["SP500", "TECH", "SECTOR"]))}
        proxies = load_job_proxies(source_job, cfg,
                                   dashboard_upload_root=dashboard_upload_root)
        runner = ProxyAnomalyRAGProcessor(cfg, llm_enabled=use_llm)
        report = runner.run(series, proxies, parameters,
                            template=str(job.get("template", "custom")), known_labels=labels)
    else:
        runner = create_anomaly_rag_processor(cfg, llm_enabled=use_llm)
        report = runner.run(series, parameters, template=str(job.get("template", "custom")),
                            known_labels=labels)
    return BatchOutcome(identifier, report.template, report)


def run_batch(jobs: list[dict[str, Any]], cfg: AppConfig, *, output_dir: Path,
              use_llm: bool = False, dashboard_upload_root: Path | None = None,
              ) -> dict[str, Any]:
    """Persist per-job evidence and an aggregate manifest; continue on job errors."""
    if not jobs or len(jobs) > 100:
        raise ValueError("Batch must have 1 to 100 jobs")
    names = [str(job.get("id", job.get("template", "custom"))) for job in jobs]
    if len(set(names)) != len(names):
        raise ValueError("Batch IDs must be unique so reports cannot overwrite each other")
    output_dir.mkdir(parents=True, exist_ok=True)
    from stratflow.clients.context import LLMContext
    llm_context = LLMContext(cfg, origin="batch", activation_confirmed=True)
    manifest: dict[str, Any] = {
        "generated_utc": datetime.now(UTC).isoformat(), "profile": cfg.profile,
        "jobs": [], "failures": 0, "llm_requested": use_llm,
    }
    with llm_context:
        for job in jobs:
            name = str(job.get("id", job.get("template", "custom")))
            try:
                outcome = run_job(job, cfg, use_llm=use_llm,
                                  dashboard_upload_root=dashboard_upload_root)
                base = output_dir / outcome.identifier
                base.with_suffix(".json").write_text(outcome.report.to_json(), encoding="utf-8")
                base.with_suffix(".md").write_text(outcome.report.to_markdown(), encoding="utf-8")
                outcome.report.scores.to_csv(base.with_suffix(".csv"), index_label="timestamp")
                manifest["jobs"].append({
                    "id": outcome.identifier, "template": outcome.template,
                    "status": "completed", "anomalies": outcome.report.summary["anomalies"],
                    "instruction_sha256": outcome.report.summary["instruction_sha256"],
                    "warnings": list(outcome.report.warnings),
                    "outputs": [f"{outcome.identifier}.{ext}" for ext in ("json", "md", "csv")],
                })
            except (ValueError, OSError, TypeError, RuntimeError) as exc:
                manifest["failures"] += 1
                manifest["jobs"].append({
                    "id": name, "status": "failed",
                    "error": llm_context.diagnose(exc),
                })
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2),
                                                encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Batch anomaly RAG: templates, retrieval, drift")
    parser.add_argument("--jobs", type=Path, help="YAML batch job definitions")
    parser.add_argument("--template", default="hourly_contextual")
    parser.add_argument("--csv", help="Input date/value CSV")
    parser.add_argument("--series-id", help="Input series already stored in SQLite")
    parser.add_argument("--demo-case", choices=[*MARKET_CASES, "hourly_contextual", "equity_proxy"])
    parser.add_argument("--proxy-csv", action="append", metavar="NAME=FILE",
                        help="Proxy level CSV; repeat to define basket components")
    parser.add_argument("--proxy-series", action="append", metavar="NAME=SERIES_ID",
                        help="Stored proxy time series; repeat for basket")
    parser.add_argument("--prompt", help="Custom prose or [ANOMALY_DETECTION_PARAMETERS] block")
    parser.add_argument("--prompt-file", type=Path, help="UTF-8 instruction text file")
    parser.add_argument("--list-templates", action="store_true")
    parser.add_argument("--profile", choices=PROFILES)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--home", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--llm", action="store_true", help="Optional LiteLLM explanation")
    parser.add_argument("--provider", choices=["ollama", "openai", "anthropic", "azure",
                                                 "deepseek", "github", "github_proxied", "custom"])
    parser.add_argument("--model", help="LiteLLM model route")
    parser.add_argument("--api-base", help="Provider endpoint URL")
    parser.add_argument("--validate-synthetic-labels", action="store_true")
    args = parser.parse_args(argv)
    if args.home is not None:
        os.environ["STRATFLOW_HOME"] = str(args.home.expanduser().resolve())
    library = load_instruction_library()
    if args.list_templates:
        print(json.dumps({name: {"title": template.title,
                                 "description": template.description,
                                 "parameters": template.parameters.__dict__}
                          for name, template in library.items()}, indent=2))
        return
    cfg = load_app_config(args.config, profile=args.profile)
    if args.llm:
        cfg = replace(cfg, llm=configure_llm(
            cfg.llm, provider=args.provider, model=args.model, api_base=args.api_base,
        ))
    if args.jobs:
        jobs = read_jobs(args.jobs)
    else:
        sources = [key for key in ("csv", "series_id", "demo_case") if getattr(args, key)]
        if len(sources) > 1:
            parser.error("Select only one of --csv, --series-id, --demo-case")
        source = sources[0] if sources else "demo_case"
        jobs = [{"id": args.template, "template": args.template,
                 source: getattr(args, source) or _DEMO_DEFAULTS.get(args.template, "hourly_contextual"),
                 "validate_synthetic_labels": args.validate_synthetic_labels}]
        if args.prompt_file and args.prompt:
            parser.error("Choose --prompt or --prompt-file")
        if args.prompt_file:
            jobs[0]["instructions"] = args.prompt_file.read_text(encoding="utf-8")
        elif args.prompt:
            jobs[0]["instructions"] = args.prompt
        if args.proxy_csv and args.proxy_series:
            parser.error("Choose proxy CSV inputs or saved proxy series")
        for option, name in ((args.proxy_csv, "proxy_csvs"),
                             (args.proxy_series, "proxy_series_ids")):
            if option:
                parsed = {}
                for item in option:
                    if "=" not in item:
                        parser.error("Proxy inputs must be NAME=PATH or NAME=SERIES_ID")
                    key, value = item.split("=", 1)
                    if not key or not value or key in parsed:
                        parser.error("Proxy inputs must have unique nonempty names")
                    parsed[key] = value
                jobs[0][name] = parsed
    directory = args.output_dir or resolve_app_paths().reports / "anomaly_rag"
    result = run_batch(jobs, cfg, output_dir=directory, use_llm=args.llm)
    print(json.dumps(result, indent=2))
    if result["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
