"""Validated, cross-channel time-series construction prompt library.

Human language is displayed/rendered using the existing Jinja-safe engine.
Execution policy is declarative YAML, not free-form LLM interpretation.
This prevents prompts from bypassing two mandatory approval gates.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
import yaml

from stratflow.agents.templates import AgentTemplate, TemplateField, custom_template
from stratflow.config import DEFAULT_LLM_CONFIG_DIR, GAP_METHODS

ASSET_CLASSES = ("EQUITY", "FXSPOT", "CREDIT", "GOV_BONDS")
SELECTION_GOALS = ("quality", "fewest_gaps", "stability")
SCREENING_METHODS = ("statistical", "ml", "vector", "rag")


@dataclass(frozen=True)
class ConstructionPlan:
    selection_goal: str = "quality"
    source_count: int = 1
    anomaly_method: str = "statistical"
    gap_method: str = "forward_fill"
    require_proxy: bool = False

    def __post_init__(self) -> None:
        if self.selection_goal not in SELECTION_GOALS:
            raise ValueError("Invalid construction selection objective")
        if not 1 <= self.source_count <= 30:
            raise ValueError("source_count must be 1..30")
        if self.anomaly_method not in SCREENING_METHODS:
            raise ValueError("Unknown construction detector")
        if self.gap_method not in GAP_METHODS:
            raise ValueError("Unknown gap methodology")

    def as_dict(self) -> dict[str, Any]:
        return vars(self).copy()


@dataclass(frozen=True)
class ConstructionPrompt:
    key: str
    template: AgentTemplate
    asset_classes: tuple[str, ...]
    agent_id: str
    plan: ConstructionPlan

    def render(self, values: Mapping[str, Any]) -> str:
        return self.template.render(values)


def load_construction_prompts(path: str | Path | None = None) -> dict[str, ConstructionPrompt]:
    source = Path(path) if path is not None else DEFAULT_LLM_CONFIG_DIR / "prompts.yaml"
    data = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    results = {}
    for key, item in data.get("construction", {}).items():
        if not isinstance(item, dict):
            raise ValueError(f"Invalid construction playbook: {key}")
        fields = {}
        for name, settings in item.get("fields", {}).items():
            settings = dict(settings)
            options = tuple(str(x) for x in settings.pop("options", []))
            fields[name] = TemplateField(name, options=options, **settings)
        template = AgentTemplate(key=key, title=item["title"], scope="time_series",
                                 prompt=item["prompt"], fields=fields,
                                 description=item.get("description", ""))
        if set(fields) - set(template.variables):
            raise ValueError(f"Unreferenced template fields: {key}")
        asset_classes = tuple(item.get("asset_classes", ASSET_CLASSES))
        if not asset_classes or set(asset_classes) - set(ASSET_CLASSES):
            raise ValueError(f"Unrecognised asset class in {key}")
        results[key] = ConstructionPrompt(key, template, asset_classes,
                                          str(item.get("agent", "anomaly_detection")),
                                          ConstructionPlan(**item.get("policy", {})))
    if not results:
        raise ValueError("No construction playbooks defined")
    return results


def render_custom_instruction(source: str, values: Mapping[str, Any]) -> str:
    """Custom text uses the same safe Jinja-simple-variable implementation."""
    if not source.strip():
        return ""
    return custom_template(source, scope="time_series").render(values)


def stage_agents(mode, selected):
    if mode == "deterministic":
        return {}
    from stratflow.llm_agents.catalogue import AgentCatalogue
    config = yaml.safe_load((DEFAULT_LLM_CONFIG_DIR / "prompts.yaml").read_text(encoding="utf-8"))
    roles = {stage: selected if role == "selected" else role
             for stage, role in config["construction_stages"][mode].items()}
    known = AgentCatalogue().agents
    if any(role != "analyst" and role not in known for role in roles.values()):
        raise ValueError("Unknown agent in construction_stages")
    return roles
