"""Construction action-definition serialization contract."""
from pathlib import Path

import yaml

from stratflow.services.construction_prompts import load_construction_prompts


ROOT = Path(__file__).resolve().parents[1]


def test_construction_action_definition_includes_agent_prompt_fields_and_policy(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "dashboard"))
    from components.construction_prompts import construction_action_text

    playbook = load_construction_prompts()["equity_quality"]
    text = construction_action_text(
        key=playbook.key,
        title=playbook.template.title,
        agent_id=playbook.agent_id,
        asset_class="EQUITY",
        prompt=playbook.template.prompt,
        variables=playbook.template.variables,
        fields=playbook.template.fields,
        plan=playbook.plan,
    )
    value = yaml.safe_load(text)
    assert value["id"] == "equity_quality"
    assert value["agent"] == "anomaly_detection"
    assert set(value["fields"]) == {"asset", "start_date", "end_date"}
    assert value["policy"]["anomaly_method"] == "statistical"
    assert max(len(line) for line in text.splitlines()) <= 100
