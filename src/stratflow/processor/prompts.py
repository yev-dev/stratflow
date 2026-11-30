"""Version-controlled prompt templates shared by CLI and Data Insights UI."""

from dataclasses import dataclass

import yaml

from stratflow.config import DEFAULT_LLM_CONFIG_DIR


@dataclass(frozen=True)
class PromptTemplate:
    name: str
    title: str
    prompt: str


def load_prompt_library() -> dict[str, PromptTemplate]:
    location = DEFAULT_LLM_CONFIG_DIR / "prompts.yaml"
    if not location.is_file():
        return {}
    raw = yaml.safe_load(location.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise TypeError("Prompt library must be a mapping")
    result = {}
    for name, details in raw.items():
        # The construction playbooks share prompts.yaml but are not ordinary
        # document prompts. They have nested policies and own validated loader.
        if name in {"construction", "construction_stages", "context_strategy"}:
            continue
        if not isinstance(details, dict) or not details.get("prompt"):
            raise ValueError(f"Prompt template {name!r} must have prompt text")
        result[name] = PromptTemplate(name, str(details.get("title", name)),
                                      str(details["prompt"]))
    return result


def strategy_instruction(stage: str) -> str:
    """Optional extensions keep older prompt libraries usable."""
    location = DEFAULT_LLM_CONFIG_DIR / "prompts.yaml"
    if not location.is_file():
        return ""
    library = yaml.safe_load(location.read_text(encoding="utf-8")) or {}
    return library.get("context_strategy", {}).get(stage, "")
