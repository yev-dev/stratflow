"""Presentation-only prompt editor shared with future workflow screens.

Variables are inferred from the safe Jinja template grammar; all runtime
business decisions belong to services/construction_prompts.py.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any
import streamlit as st
import yaml

from stratflow.agents.templates import custom_template, infer_field
from stratflow.services.construction_prompts import load_construction_prompts, ConstructionPlan


@dataclass(frozen=True)
class PromptFormResult:
    key: str
    prompt: str
    values: dict[str, Any]
    plan: ConstructionPlan
    error: str | None = None


def render_construction_prompt(asset_class: str, asset: str, *, agent_id: str | None = None,
                               min_date: date | None = None, max_date: date | None = None,
                               key: str = "sf_prompt", default_instruction: str = "") -> PromptFormResult:
    """Render only currently applicable templates and editable variables."""
    catalogue = {k: v for k, v in load_construction_prompts().items()
                 if asset_class in v.asset_classes and (agent_id is None or agent_id == v.agent_id)}
    if not catalogue:
        st.caption("No predefined prompt for this agent and asset class; use a custom instruction.")
    selected = st.selectbox("Workflow prompt", [*catalogue, "custom"],
        format_func=lambda x: "Custom instruction" if x == "custom" else catalogue[x].template.title,
        key=f"{key}_template")
    original = selected
    if selected == "custom":
        raw = st.text_area("Your workflow instructions", height="content",
            value=default_instruction or "Review {{ asset }} and recommend a construction plan.",
            key=f"{key}_custom")
        st.caption("Use {{ asset }}, {{ start_date }} or any named input in double braces.")
        try:
            template = custom_template(raw, scope="time_series")
        except ValueError as exc:
            st.error(str(exc))
            return PromptFormResult(selected, "", {}, ConstructionPlan(), str(exc))
    else:
        template = catalogue[selected].template
        raw = st.text_area("Your workflow instructions", value=template.prompt, height="content",
                           key=f"{key}_{selected}_instructions")
        if raw != template.prompt:
            try:
                template = custom_template(raw, scope="time_series")
            except ValueError as exc:
                st.error(str(exc))
                return PromptFormResult(selected, "", {}, ConstructionPlan(), str(exc))
    values: dict[str, Any] = {}
    for variable in template.variables:
        spec = template.fields.get(variable) or infer_field(variable)
        label = spec.label or variable.replace("_", " ").title()
        ident = f"{key}_{selected}_{variable}"
        if spec.type == "date":
            initial = ((min_date or date.today()-timedelta(days=365)) if variable == "start_date"
                       else (max_date or date.today()))
            # Reset the suggested range once the first data file supplies real dates.
            if min_date is not None:
                ident += "_with_data"
            values[variable] = st.date_input(label, value=initial, key=ident).isoformat()
        elif spec.type == "asset":
            values[variable] = st.text_input(label, value=asset if variable == "asset" else
                                              str(spec.default or ""), key=ident)
        elif spec.type == "select":
            values[variable] = st.selectbox(label, spec.options, key=ident)
        elif spec.type == "boolean":
            values[variable] = st.checkbox(label, value=bool(spec.default), key=ident)
        elif spec.type == "number":
            values[variable] = st.number_input(label, value=float(spec.default or 0), key=ident)
        else:
            values[variable] = st.text_input(label, value=str(spec.default or ""), key=ident)
    try:
        rendered = template.render(values) if template.prompt else ""
    except (ValueError, TypeError) as exc:
        st.warning(str(exc))
        return PromptFormResult(selected, "", values, ConstructionPlan(), str(exc))
    plan = catalogue[selected].plan if selected != "custom" else ConstructionPlan()
    st.caption("Plan settings are validated by the construction service; instructions alone "
               "cannot skip reviews or change data.")
    if selected == "custom":
        a, b = st.columns(2)
        objective = a.selectbox("Selection goal", ["quality", "fewest_gaps", "stability"], key=f"{key}_objective")
        count = b.number_input("Suggest number of vendors", min_value=1, max_value=30, value=1,
                               key=f"{key}_source_count")
        plan = ConstructionPlan(selection_goal=objective, source_count=int(count))
        with st.expander("Selected agent action (YAML)", expanded=True):
            action_text = construction_action_text(
                key=selected,
                title="Custom instruction" if selected == "custom" else catalogue[selected].template.title,
                agent_id=agent_id,
                asset_class=asset_class,
                prompt=template.prompt,
                variables=template.variables,
                fields=template.fields,
                plan=plan,
            )
            st.caption("The action definition combines the selected agent, prompt inputs and enforced policy.")
            st.text_area(
                "Selected agent action YAML",
                value=action_text,
                height=min(420, max(220, 18 * len(action_text.splitlines()))),
                disabled=True,
                label_visibility="collapsed",
                key=f"{key}_{selected}_action_definition",
            )
    if rendered:
        with st.expander("View rendered instructions", expanded=True):
            st.code(rendered, language=None, wrap_lines=True, height="content")
    effective_key = original if original == "custom" or raw == catalogue[original].template.prompt else "custom"
    return PromptFormResult(effective_key, rendered, values, plan)


def construction_action_text(*, key: str, title: str, agent_id: str | None,
                             asset_class: str, prompt: str, variables: tuple[str, ...],
                             fields, plan: ConstructionPlan) -> str:
    field_yaml = {}
    for name in variables:
        spec = fields.get(name) or infer_field(name)
        field_yaml[name] = {"type": spec.type, "label": spec.label, "required": spec.required}
        if spec.default is not None:
            field_yaml[name]["default"] = spec.default
        if spec.options:
            field_yaml[name]["options"] = list(spec.options)
    definition = {
        "id": key,
        "title": title,
        "asset_classes": [asset_class],
        "agent": agent_id,
        "prompt": prompt,
        "fields": field_yaml,
        "policy": plan.as_dict(),
    }
    return yaml.safe_dump(
        definition, sort_keys=False, allow_unicode=True,
        width=62, default_flow_style=False,
    ).rstrip()
