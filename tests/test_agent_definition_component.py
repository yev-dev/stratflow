"""Shared agent-definition widget contract."""
from pathlib import Path

import yaml

from stratflow.llm_agents import AgentCatalogue


ROOT = Path(__file__).resolve().parents[1]


def test_agent_definition_serializes_complete_yaml(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "dashboard"))
    from components.agent_definition import (
        agent_definition_text,
        render_selected_agent_definition,
    )

    assert callable(render_selected_agent_definition)

    catalogue = AgentCatalogue()
    rendered = agent_definition_text("anomaly_detection", catalogue)
    value = yaml.safe_load(rendered)
    assert value["name"] == "Anomaly Detection Analyst"
    assert value["goal"]
    assert "inspect_series_quality" in value["tools"]
    assert "detect_anomalies" in value["default_tools"]
    assert value["outputs"]
    assert max(len(line) for line in rendered.splitlines()) <= 90
