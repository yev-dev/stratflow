"""Batch CLI job schema, storage, custom instructions and audit outputs."""

from pathlib import Path

import pytest

from stratflow.anomaly_rag.batch import read_jobs, resolve_instruction, run_batch
from stratflow.anomaly_rag.proxies import generate_equity_proxy_case
from stratflow.config import load_app_config


def test_example_batch_executes_all_templates_without_external_llm(tmp_path, monkeypatch):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path / "home"))
    cfg = load_app_config(profile="dev")
    file = Path(__file__).resolve().parents[1] / "config" / "anomaly_batch_example.yaml"
    jobs = read_jobs(file)
    assert len(jobs) == 8
    outputs = tmp_path / "reports"
    manifest = run_batch(jobs, cfg, output_dir=outputs)
    assert manifest["failures"] == 0
    for job in jobs:
        for extension in ("json", "md", "csv"):
            assert (outputs / f"{job['id']}.{extension}").is_file()
    assert (outputs / "manifest.json").is_file()
    assert (outputs / "equity_vs_index_basket.csv").is_file()
    text = (outputs / "equity_vs_index_basket.md").read_text(encoding="utf-8")
    assert "Proxy comparison" in text
    assert "SP500" in text


def test_batch_reads_explicit_proxy_csvs_and_records_comparison(monkeypatch, tmp_path):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path / "home"))
    sample = generate_equity_proxy_case(n=520)
    target = tmp_path / "target.csv"
    sample.target.rename("value").to_frame().to_csv(target, index_label="date")
    proxy_paths = {}
    for name in sample.proxies:
        location = tmp_path / f"{name}.csv"
        sample.proxies[name].rename("value").to_frame().to_csv(location,
                                                                index_label="date")
        proxy_paths[name] = str(location)
    cfg = load_app_config()
    jobs = [{"id": "custom_basket", "template": "equity_proxy_basket",
             "csv": str(target), "proxy_csvs": proxy_paths}]
    manifest = run_batch(jobs, cfg, output_dir=tmp_path / "reports")
    assert manifest["failures"] == 0
    assert manifest["jobs"][0]["anomalies"] >= 0


def test_batch_supports_custom_prompt_and_numeric_overrides():
    params = resolve_instruction({
        "template": "fx_spot", "instructions": "Examine stale ticks only.",
        "parameters": {"window_size": 15, "z_score_threshold": 2.7},
    })
    assert params.window_size == 15
    assert params.z_score_threshold == 2.7
    assert params.instruction == "Examine stale ticks only."
    with pytest.raises(ValueError, match="Unsupported parameter"):
        resolve_instruction({"template": "fx_spot", "parameters": {"eval": "os.system"}})


def test_batch_rejects_colliding_or_unsafe_ids(monkeypatch, tmp_path):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path / "home"))
    cfg = load_app_config(profile="dev")
    with pytest.raises(ValueError, match="unique"):
        run_batch([{"id": "repeat"}, {"id": "repeat"}], cfg, output_dir=tmp_path)
    manifest = run_batch([{"id": "../../escape", "demo_case": "fx_spot",
                           "template": "fx_spot"}], cfg, output_dir=tmp_path / "reports")
    assert manifest["failures"] == 1
    assert not (tmp_path / "escape.json").exists()
