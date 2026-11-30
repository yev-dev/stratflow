"""Shared typed prompt templates, safe Jinja substitutions and UI field metadata.

Only ``{{ simple_name }}`` and ``${simple_name}`` placeholders are supported.
There is no user-supplied Jinja control flow, filters, function calls or attribute
access. Rendering is deterministic and independent of any model provider.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
import re
from typing import Any, Mapping

import yaml
from jinja2 import StrictUndefined
from jinja2.sandbox import SandboxedEnvironment

from stratflow.config import AgentTemplateSettings, DEFAULT_LLM_CONFIG_DIR

_IDENT = r"[A-Za-z_][A-Za-z0-9_]*"
_DOLLAR = re.compile(r"\$\{(" + _IDENT + r")\}")
_VARIABLE = re.compile(r"\{\{\s*(" + _IDENT + r")\s*\}\}")
_MAX_TEMPLATE = 20000
_ALLOWED_TYPES = {"text", "date", "asset", "number", "select", "boolean"}
_DEFAULT_PATH = DEFAULT_LLM_CONFIG_DIR / "agent_templates.yaml"
_JINJA = SandboxedEnvironment(undefined=StrictUndefined, autoescape=False)


def normalize_prompt(source: str) -> str:
    """Convert ${field} to Jinja syntax and reject expressions/statements.

    Fails closed for unsupported syntax rather than silently dropping inputs.
    """
    if len(source) > _MAX_TEMPLATE:
        raise ValueError("Template exceeds maximum source length")
    if "{%" in source or "{#" in source:
        raise ValueError("Jinja statements/comments are not permitted in prompt templates")
    normalized = _DOLLAR.sub(lambda m: "{{ " + m.group(1) + " }}", source)
    if re.sub(_VARIABLE, "", normalized).find("{{") >= 0 or "}}" in re.sub(_VARIABLE, "", normalized):
        raise ValueError("Only simple {{ variable }} substitutions are supported")
    if "${" in normalized:
        raise ValueError("Invalid ${variable} placeholder")
    return normalized


def variables_in(source: str) -> tuple[str, ...]:
    normalized = normalize_prompt(source)
    return tuple(dict.fromkeys(_VARIABLE.findall(normalized)))


@dataclass(frozen=True)
class TemplateField:
    name: str
    type: str = "text"
    label: str = ""
    required: bool = True
    default: Any = None
    options: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not re.fullmatch(_IDENT, self.name):
            raise ValueError(f"Invalid field name {self.name!r}")
        if self.type not in _ALLOWED_TYPES:
            raise ValueError(f"Unsupported field type {self.type!r}")
        if self.type == "select" and not self.options:
            raise ValueError(f"Select field {self.name!r} needs options")


@dataclass(frozen=True)
class AgentTemplate:
    key: str
    title: str
    scope: str
    prompt: str
    description: str = ""
    tools: tuple[str, ...] = ()
    fields: dict[str, TemplateField] = field(default_factory=dict)

    @property
    def variables(self) -> tuple[str, ...]:
        return variables_in(self.prompt)

    def render(self, values: Mapping[str, Any], *, max_chars: int = 12000) -> str:
        normalized = normalize_prompt(self.prompt)
        missing = [name for name in self.variables if name not in values or values[name] is None or (
            self.fields.get(name, TemplateField(name)).required and str(values[name]).strip() == "")]
        if missing:
            raise ValueError("Template variables not supplied: " + ", ".join(missing))
        context: dict[str, Any] = {}
        for name in self.variables:
            value = values[name]
            spec = self.fields.get(name, infer_field(name))
            if spec.type == "date":
                try:
                    value = date.fromisoformat(str(value)).isoformat()
                except ValueError as exc:
                    raise ValueError(f"{name} requires an ISO date") from exc
            if spec.type == "number":
                value = float(value)
            if spec.type == "select" and str(value) not in spec.options:
                raise ValueError(f"Invalid option for {name}")
            if len(str(value)) > 1000:
                raise ValueError(f"Template input {name} is too long")
            context[name] = value
        if "start_date" in context and "end_date" in context:
            if str(context["start_date"]) > str(context["end_date"]):
                raise ValueError("start_date must be on or before end_date")
        rendered = _JINJA.from_string(normalized).render(**context).strip()
        if len(rendered) > max_chars:
            raise ValueError("Rendered agent prompt exceeds configured character limit")
        return rendered


def infer_field(name: str) -> TemplateField:
    kind = ("date" if name.endswith("_date") or name in {"start_date", "end_date"}
            else "asset" if name in {"asset", "ticker", "benchmark", "proxy"}
            else "text")
    return TemplateField(name=name, type=kind, label=name.replace("_", " ").title())


def custom_template(prompt: str, *, scope: str = "any") -> AgentTemplate:
    names = variables_in(prompt)
    return AgentTemplate(key="custom", title="Custom instruction", scope=scope,
                         prompt=prompt, fields={key: infer_field(key) for key in names})


def _fields(parsed: dict[str, Any], prompt: str) -> dict[str, TemplateField]:
    specs = {}
    for name, item in parsed.items():
        if not isinstance(item, dict):
            raise ValueError(f"Field {name} configuration must be a mapping")
        data = dict(item)
        options = tuple(str(opt) for opt in data.pop("options", ()))
        if set(data) - {"type", "label", "required", "default"}:
            raise ValueError(f"Unsupported UI metadata for {name}")
        specs[name] = TemplateField(name=name, options=options, **data)
    unknown = set(specs) - set(variables_in(prompt))
    if unknown:
        raise ValueError("Field metadata without prompt variable: " + str(sorted(unknown)))
    return {name: specs.get(name, infer_field(name)) for name in variables_in(prompt)}


def load_agent_templates(settings: AgentTemplateSettings | None = None,
                         *, scope: str | None = None,
                         path: str | Path | None = None) -> dict[str, AgentTemplate]:
    settings = settings or AgentTemplateSettings()
    if path is not None:
        source = Path(path).expanduser()
    else:
        source = Path(settings.library_path).expanduser()
        if not source.is_absolute() and not source.is_file():
            if settings.library_path != "llm_config/agent_templates.yaml":
                raise FileNotFoundError(f"Agent template catalogue not found: {source}")
            source = _DEFAULT_PATH
    parsed = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    if not isinstance(parsed, dict) or not isinstance(parsed.get("templates"), dict):
        raise ValueError("Agent template YAML must contain a templates mapping")
    library: dict[str, AgentTemplate] = {}
    for key, item in parsed["templates"].items():
        if not isinstance(item, dict) or not isinstance(item.get("prompt"), str):
            raise ValueError(f"Invalid agent template {key!r}")
        mode = item.get("scope", "any")
        if mode not in {"any", "data_insights", "time_series"}:
            raise ValueError(f"Invalid agent template scope {mode!r}")
        if scope and mode not in (scope, "any"):
            continue
        prompt = item["prompt"]
        if not isinstance(item.get("tools", []), list) or not all(
            isinstance(value, str) and re.fullmatch(_IDENT, value)
            for value in item.get("tools", [])):
            raise ValueError(f"Invalid tool allowlist for {key}")
        library[key] = AgentTemplate(key=key, title=item.get("title", key),
                                     scope=mode, description=item.get("description", ""),
                                     tools=tuple(item.get("tools", ())),
                                     prompt=prompt, fields=_fields(item.get("fields", {}), prompt))
    return library


def render_agent_prompt(*, template: str | None = None,
                        custom: str | None = None,
                        values: Mapping[str, Any] | None = None,
                        scope: str = "time_series",
                        settings: AgentTemplateSettings | None = None) -> str:
    """One shared entry point used by dashboard, CLI and Python callers."""
    if bool(template) == bool(custom):
        raise ValueError("Supply exactly one of template or custom")
    settings = settings or AgentTemplateSettings()
    if custom is not None:
        item = custom_template(custom, scope=scope)
    else:
        library = load_agent_templates(settings, scope=scope)
        if template not in library:
            raise ValueError(f"Unknown {scope} agent template {template!r}")
        item = library[template]
    return item.render(values or {}, max_chars=settings.max_rendered_chars)
