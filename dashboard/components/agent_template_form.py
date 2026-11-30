"""Reusable collapsible Streamlit agent template renderer, independent of domain.

Import from either dashboard tab. Controls derive from Jinja field metadata or
inferred {{ variable }}/{{ variable }} placeholders in custom templates.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import streamlit as st
from stratflow.agents.templates import custom_template, load_agent_templates
from stratflow.config import AgentTemplateSettings


@dataclass(frozen=True)
class TemplateUIResult:
    prompt: str
    template: str
    values: dict[str, Any]
    error: str | None = None
    tools: tuple[str, ...] = ()


def render_agent_template_form(*, scope: str, settings: AgentTemplateSettings,
                               key_prefix: str, assets: list[str] | None = None,
                               default_template: str = "custom",
                               expanded: bool = False) -> TemplateUIResult:
    """Render dynamic widgets inside an expander, returning a ready-to-use prompt."""
    templates = load_agent_templates(settings, scope=scope)
    names = ["custom", *templates.keys()]
    if default_template not in names:
        default_template = "custom"
    with st.expander("LLM instruction template & parameters", expanded=expanded):
        selection = st.selectbox("Agent template", names,
                                 index=names.index(default_template),
                                 format_func=lambda key: "Custom instructions" if key == "custom"
                                 else templates[key].title,
                                 key=f"{key_prefix}_template")
        if selection == "custom":
            st.caption("Define placeholders such as `{{ start_date }}`, `{{ end_date }}` and "
                       "`{{ asset }}` (or Jinja `{{ start_date }}`). The form automatically "
                       "adds date/asset/text inputs. Only simple variable substitutions "
                       "are allowed; template code cannot execute arbitrary functions.")
            source = st.text_area("Custom prompt", height="content",
                                  placeholder="Inspect {{ asset }} from {{ start_date }} to {{ end_date }}",
                                  key=f"{key_prefix}_custom_prompt")
            try:
                item = custom_template(source, scope=scope)
            except ValueError as exc:
                st.warning(str(exc))
                return TemplateUIResult("", "custom", {}, str(exc))
        else:
            item = templates[selection]
            st.caption(item.description)
            st.code(item.prompt, language="jinja2")
        values: dict[str, Any] = {}
        for name in item.variables:
            field = item.fields[name]
            label = field.label or name.replace("_", " ").title()
            key = f"{key_prefix}_{selection}_{name}"
            if field.type == "date":
                initial = date.today() - timedelta(days=365) if name == "start_date" else date.today()
                if field.default is not None:
                    initial = date.fromisoformat(str(field.default))
                values[name] = st.date_input(label, value=initial, key=key).isoformat()
            elif field.type == "asset" and assets:
                values[name] = st.selectbox(label, assets, key=key)
            elif field.type == "select":
                values[name] = st.selectbox(label, field.options, key=key)
            elif field.type == "boolean":
                values[name] = st.checkbox(label, value=bool(field.default), key=key)
            elif field.type == "number":
                values[name] = st.number_input(label, value=float(field.default or 0), key=key)
            else:
                values[name] = st.text_input(label, value=str(field.default or ""), key=key)
        if not item.prompt.strip():
            return TemplateUIResult("", selection, values)
        try:
            rendered = item.render(values, max_chars=settings.max_rendered_chars)
            st.caption("Preview — placeholders replaced before the LLM receives the instruction")
            st.code(rendered, language=None, wrap_lines=True, height="content")
            return TemplateUIResult(rendered, selection, values, tools=item.tools)
        except (ValueError, TypeError) as exc:
            st.warning(f"Complete the template parameters: {exc}")
            return TemplateUIResult("", selection, values, str(exc))
