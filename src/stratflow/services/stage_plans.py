"""Translate analyst instructions into bounded, previewable construction operations."""
from dataclasses import replace
from datetime import date
import json
import math
from hashlib import sha256
import re
from uuid import uuid4

import pandas as pd
import yaml

from stratflow.clients.context import LLMContext
from stratflow.clients.llm import LLMRequest
from stratflow.config import DEFAULT_LLM_CONFIG_DIR, GAP_METHODS
from stratflow.gap_filling import create_gap_filler
from stratflow.processor.prompts import strategy_instruction
from stratflow.services.llm_responses import (
    normalize_response,
    parse_normalized_json,
    parse_construction_markdown,
)
from stratflow.utils.analyst import current_analyst

SOURCE = "awaiting_source_selection"
GAP = "awaiting_gap_fill"
FINAL = "awaiting_final_approval"


def actions(stage):
    supported = {"screening": {"statistical", "ml", "vector", "rag"},
                 "source_selection": {"priority", "best_quality"},
                 "gap_filling": {*GAP_METHODS, "rl"}, "final_review": {"approve", "reject"}}
    config = yaml.safe_load((DEFAULT_LLM_CONFIG_DIR / "construction_actions.yaml").read_text())
    values = config[stage]
    if not isinstance(values, list) or not values or set(values) - supported[stage]:
        raise ValueError(f"Invalid action library for {stage}")
    return values


def _periods(plan, index):
    if not isinstance(plan, dict) or set(plan) - {"periods", "otherwise"}:
        raise ValueError("Specify dated periods and an optional otherwise rule")
    periods = plan.get("periods", [])
    if not isinstance(periods, list) or len(periods) > 100:
        raise ValueError("Supply at most 100 dated periods")
    days = pd.Series(index.date, index=index)
    remaining = pd.Series(True, index=index)
    intervals = []
    for rule in periods:
        if not isinstance(rule, dict):
            raise ValueError("Each period must be an object")
        start, end = (date.fromisoformat(rule[k]) for k in ("start", "end"))
        if start > end or any(start <= b and end >= a for a, b in intervals):
            raise ValueError("Clarify reversed or overlapping inclusive dates")
        intervals.append((start, end))
        mask = days.between(start, end)
        if not mask.any():
            raise ValueError(f"No observations between {start} and {end}")
        remaining &= ~mask
        yield mask, {k: v for k, v in rule.items() if k not in ("start", "end")}
    if remaining.any():
        if not isinstance(plan.get("otherwise"), dict):
            raise ValueError("Which source or method applies outside the specified dates?")
        yield remaining, plan["otherwise"]


def fingerprint(output, assigned):
    data = pd.concat([output, assigned], axis=1)
    return sha256(pd.util.hash_pandas_object(data).values.tobytes()).hexdigest()


def evaluate(service, run, plan, allow_lookahead=False):
    """Dry-run every rule on persisted data. Return output, per-tick decisions and evidence."""
    sources = run["stage"] == SOURCE
    if sources:
        frame = pd.concat({row["source"]: service.store.select_series(row["series_id"])
                           for row in run["candidates"]}, axis=1).sort_index()
        output = pd.Series(float("nan"), index=frame.index, name=run["asset"])
    elif run["stage"] == GAP:
        baseline = service.store.select_series(run["state"]["merged_series_id"])
        output = baseline.copy()
    else:
        raise ValueError("This gate does not accept dated rules")
    assigned = pd.Series(index=output.index, dtype=object)
    evidence = []
    fills = {}
    for mask, rule in _periods(plan, output.index):
        evidence_row = {"from": str(output.index[mask][0].date()),
                        "through": str(output.index[mask][-1].date()), "ticks": int(mask.sum())}
        if sources:
            if rule == {"criterion": "stability"}:
                # Compare vendors on the same adjacent observations within this period.
                returns = frame.pct_change(fill_method=None).where(mask & mask.shift(fill_value=False), axis=0)
                common = returns.replace([float("inf"), -float("inf")], float("nan")).dropna()
                if len(common) < 2:
                    raise ValueError("Too few common consecutive returns to compare stability. Specify a vendor.")
                scores = common.std().sort_values()
                if len(scores) > 1 and math.isclose(scores.iloc[0], scores.iloc[1], abs_tol=1e-12):
                    raise ValueError("Stability scores tie. Specify the preferred vendor.")
                choice = scores.index[0]
            elif rule == {"criterion": "best_quality"}:
                choice = max(run["candidates"], key=lambda row:
                             row["quality"]["quality_score"])["source"]
                evidence_row.update(quality_score={r["source"]: r["quality"]["quality_score"]
                                                    for r in run["candidates"]})
            elif set(rule) == {"source"} and rule["source"] in frame:
                choice = rule["source"]
            else:
                raise ValueError("Specify a registered source or the stability criterion")
            output.loc[mask] = frame.loc[mask, choice]
        else:
            if set(rule) != {"method"} or rule["method"] not in GAP_METHODS or rule["method"] not in actions("gap_filling"):
                raise ValueError("Specify an enabled numeric gap method")
            choice = rule["method"]
            if choice not in fills:
                proxy = None
                if choice.startswith("proxy_"):
                    if not run["state"].get("proxy_series_id"):
                        raise ValueError("Attach a proxy before selecting a proxy method")
                    proxy = service.store.select_series(run["state"]["proxy_series_id"])
                settings = replace(service.config.gap_filling, enabled=True, method=choice,
                                   allow_lookahead=allow_lookahead)
                fills[choice] = create_gap_filler(settings, proxy=proxy).fill(baseline).filled
            missing = mask & baseline.isna()
            output.loc[missing] = fills[choice].loc[missing]
            evidence_row["filled"] = int(output.loc[missing].notna().sum())
        assigned.loc[mask] = choice
        evidence.append({**evidence_row, "selection": choice, "missing_after": int(output[mask].isna().sum())})
    if output.count() == 0 or (not sources and output.isna().any()):
        raise ValueError("This plan leaves unresolved observations. Revise the assigned sources or methods.")
    return output, assigned, evidence


def _record(service, run, event, record):
    service.store.transition_construction_run(run["run_id"], run["stage"], run["stage"],
        {**run["state"], "stage_request": record}, actor=current_analyst(), event=event, details=record)


def _calendar_cutoff(service, run, instruction: str) -> date | None:
    match = re.search(
        r"\b(January|February|March|April|May|June|July|August|September|October|November|December)"
        r"\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(20\d{2}))?\b",
        instruction, re.IGNORECASE)
    if not match:
        return None
    month, day, explicit_year = match.groups()
    frame = pd.concat({
        row["source"]: service.store.select_series(row["series_id"])
        for row in run["candidates"]
    }, axis=1).sort_index()
    if frame.empty:
        return None
    years = [int(explicit_year)] if explicit_year else sorted(set(frame.index.year))
    resolved = []
    for year in years:
        try:
            candidate = pd.Timestamp(f"{month} {int(day)} {year}").date()
        except ValueError:
            continue
        if frame.index[0].date() <= candidate <= frame.index[-1].date():
            resolved.append(candidate)
    return resolved[0] if len(resolved) == 1 else None


def _parse_source_schedule(service, run, instruction: str) -> dict | None:
    """Compatibility wrapper for older callers; use stage-plan parsing below."""
    return _parse_instruction_schedule(service, run, instruction)


def _calendar_index(service, run):
    if run["stage"] == SOURCE:
        frame = pd.concat({
            row["source"]: service.store.select_series(row["series_id"])
            for row in run["candidates"]
        }, axis=1).sort_index()
    elif run["stage"] == GAP:
        series = service.store.select_series(run["state"]["merged_series_id"])
        frame = series.to_frame(run["asset"])
    else:
        return None
    return frame.index if not frame.empty else None


def _resolve_criteria(instruction: str, run: dict) -> list[tuple[int, dict]]:
    lowered = instruction.lower()
    choices: list[tuple[int, dict]] = []
    if run["stage"] == SOURCE:
        for row in run["candidates"]:
            start = 0
            name = row["source"]
            while True:
                position = lowered.find(name.lower(), start)
                if position < 0:
                    break
                choices.append((position, {"source": name}))
                start = position + len(name)
        for phrase in ("best quality", "highest quality", "best_quality"):
            for match in re.finditer(re.escape(phrase), lowered):
                choices.append((match.start(), {"criterion": "best_quality"}))
        for phrase in ("most stable", "stability"):
            for match in re.finditer(re.escape(phrase), lowered):
                choices.append((match.start(), {"criterion": "stability"}))
    elif run["stage"] == GAP:
        for method in actions("gap_filling"):
            readable = method.replace("_", " ")
            for phrase in {method, readable}:
                for match in re.finditer(rf"\b{re.escape(phrase)}\b", lowered):
                    choices.append((match.start(), {"method": method}))
    choices.sort(key=lambda item: item[0])
    unique = []
    for item in choices:
        if item[1] not in [existing[1] for existing in unique]:
            unique.append(item)
    return unique


def _parse_instruction_schedule(service, run, instruction: str) -> dict | None:
    """Resolve simple whole-series or cutoff-based registered actions."""
    if run["stage"] not in {SOURCE, GAP}:
        return None
    choices = _resolve_criteria(instruction, run)
    if not choices:
        return None
    index = _calendar_index(service, run)
    if index is None:
        return None
    lowered = instruction.lower()
    cutoff_markers = ("until", "till", "before", "through")
    onward_markers = ("after", "from", "going forward", "onward")
    has_cutoff = (any(marker in lowered for marker in cutoff_markers)
                  and any(marker in lowered for marker in onward_markers))
    if not has_cutoff:
        return None
    cutoff = _calendar_cutoff(service, run, instruction)
    if cutoff is None or len(choices) < 2:
        return None
    first = index[0].date()
    if cutoff < first or cutoff >= index[-1].date():
        return None
    return {
        "periods": [{
            "start": first.isoformat(),
            "end": cutoff.isoformat(),
            **choices[0][1],
        }],
        "otherwise": choices[-1][1],
    }


def _parse_source_schedule_legacy(service, run, instruction: str) -> dict | None:
    """Resolve simple 'Vendor until DATE, other vendor after DATE' instructions."""
    if run["stage"] != SOURCE:
        return None
    lowered = instruction.lower()
    cutoff_markers = ("until", "till", "before", "through")
    onward_markers = ("after", "from", "going forward", "onward")
    if not any(marker in lowered for marker in cutoff_markers) or not any(
            marker in lowered for marker in onward_markers):
        return None
    cutoff = _calendar_cutoff(service, run, instruction)
    if cutoff is None:
        return None
    mentions = sorted(
        (lowered.find(row["source"].lower()), row["source"])
        for row in run["candidates"] if row["source"].lower() in lowered
    )
    names = []
    for _, name in mentions:
        if name not in names:
            names.append(name)
    if len(names) != 2:
        return None
    frame = pd.concat({
        row["source"]: service.store.select_series(row["series_id"])
        for row in run["candidates"]
    }, axis=1).sort_index()
    first = frame.index[0].date()
    if cutoff <= first or cutoff > frame.index[-1].date():
        return None
    return {
        "periods": [{
            "start": first.isoformat(),
            "end": cutoff.isoformat(),
            "source": names[0],
        }],
        "otherwise": {"source": names[1]},
    }


def propose(service, run_id, instruction, *, allow_lookahead=False, client=None):
    with service.store.atomic():
        run = service.get(run_id)
        if run["stage"] not in {SOURCE, GAP, FINAL} or run["state"].get("workflow_mode") != "llm":
            raise ValueError("Open an LLM workflow gate first")
        if not instruction.strip():
            raise ValueError("Enter an instruction")
        request = dict(id=uuid4().hex, stage=run["stage"], instruction=instruction,
                       allow_lookahead=allow_lookahead, status="requested")
        _record(service, run, "stage_instruction_requested", request)
    previous = run["state"].get("stage_request", {})
    state = run["state"]
    stage = run["stage"]
    context = {"asset": run["asset"], "stage": stage}
    if previous.get("stage") == stage and previous.get("status") == "clarification":
        context["previous_instruction"] = previous["instruction"]
        context["clarification_question"] = previous["question"]
    if stage == FINAL:
        context["comparison"] = state.get("comparison")
        guidance = 'Return {"review":"summary"} or {"question":"clarification question"}. '
        strategy = "final_review"
    else:
        guidance = (
            'Return only a JSON object. Use the current instruction and any relevant clarification. '
            'For ambiguity or unsupported actions return {"question":"clarification question"}. '
        )
        if stage == SOURCE:
            strategy = "source_selection"
            context["screening"] = {r["source"]: {
                "missing_rate": r["quality"].get("missing_rate"),
                "anomaly_rate": r["quality"].get("anomaly_rate"),
                "quality_score": r["quality"].get("quality_score"),
            } for r in run["candidates"]}
            guidance += (
                'Each rule must be exactly {"source":"FactSet"}, '
                '{"criterion":"best_quality"}, or {"criterion":"stability"}. '
                'For “use the best quality suggested source but from August 1 use FactSet going forward”, '
                'return periods before August 1 with best_quality and otherwise with FactSet. '
            )
        else:
            strategy = "gap_filling"
            context.update(
                approved_sources=state.get("selected_sources", []),
                gap_methods=[m for m in actions("gap_filling") if m in GAP_METHODS],
                lookahead_permitted=allow_lookahead,
                proxy_available=bool(state.get("proxy_series_id")),
                configured_method=state.get("plan", {}).get("gap_method"),
            )
            guidance += 'Each rule uses {"method":"exact enabled method"}. '
    try:
        plan = _parse_source_schedule(service, run, instruction)
        if plan is not None:
            request["model"] = "deterministic-instruction-parser"
            request["usage"] = {}
            request["provider_summary"] = "Validated locally from registered vendor names and source calendar."
            response = normalize_response(json.dumps(plan, separators=(",", ":")), plan)
            request.update(response)
        else:
            if not service.config.llm.enabled and client is None:
                raise ValueError("Enable the workflow LLM and retry")
            with LLMContext(service.config, run_id) as session:
                reply = (client or session.chat).request(LLMRequest(prompt=instruction,
                    instructions=guidance + strategy_instruction(strategy),
                    context=json.dumps(context), api_token=service.config.llm.api_token,
                    response_format={"type": "json_object"},
                     max_tokens=max(service.config.llm.max_tokens, 4096)))
            request["model"] = reply.model
            request["usage"] = reply.usage
            request["raw_response"] = str(reply.text)
            request["adapter_raw_response"] = str(getattr(reply, "raw_text", "") or reply.text)
            request["extraction_warning"] = str(getattr(reply, "extraction_warning", ""))
            request["llm_response"] = request["raw_response"]
            try:
                plan = parse_normalized_json(reply.text)
            except json.JSONDecodeError:
                if run["stage"] == SOURCE:
                    allowed = [str(row["source"]) for row in run["candidates"]]
                    markdown = parse_construction_markdown(reply.text, allowed)
                    plan = {
                        "periods": [],
                        "otherwise": {"source": markdown["recommendation"]},
                    }
                else:
                    raise
        if "question" in plan:
            raise ValueError(str(plan["question"]))
        if run["stage"] == FINAL:
            if set(plan) != {"review"} or not isinstance(plan["review"], str):
                raise ValueError("Clarify the comparison you want reviewed")
            request.update(status="reviewed", review=plan["review"])
        else:
            output, assigned, evidence = evaluate(service, run, plan, allow_lookahead)
            request.update(status="ready", plan=plan, evidence=evidence, fingerprint=fingerprint(output, assigned))
    except json.JSONDecodeError:
        request.update(status="clarification", question="The model returned an incomplete plan. Restate the dates and the action for each period.")
    except (ValueError, KeyError, TypeError) as exc:
        request.update(status="clarification", question=str(exc))
    except Exception as exc:
        request.update(status="failed", question=f"{type(exc).__name__}: check provider settings and retry")
    if request.get("normalized_response") is None and request.get("raw_response"):
        request.update(normalize_response(request["raw_response"]))
    with service.store.atomic():
        latest = service.get(run_id)
        if latest["stage"] != run["stage"]:
            raise ValueError("A newer request or gate replaced this request")
        latest_request = latest["state"].get("stage_request", {})
        if latest_request.get("id") != request["id"]:
            # A later UI request won the race; preserve it rather than overwriting it.
            return latest_request
        _record(service, latest, "stage_instruction_" + request["status"], request)
        agent = latest["state"].get("stage_agents", {}).get(
            strategy, latest["state"].get("agent_id", "time_series_react"))
        explanation = (request.get("provider_summary") or request.get("review")
                       or request.get("question") or
                       "Applied and validated the instruction as a previewable stage plan.")
        service.store.record_construction_reasoning(
            run_id, strategy, mode="llm", agent=agent, model=request.get("model", ""),
            recommendation=("clarification" if request["status"] == "clarification"
                            else request.get("status", "review")),
            explanation=str(explanation),
            evidence={
                "instruction": instruction[:3000],
                "raw_response": request.get("raw_response", ""),
                "normalized_response": request.get("normalized_response"),
                "llm_response": request.get("raw_response", ""),
                "provider_summary": request.get("provider_summary", ""),
                "status": request["status"],
                "plan": request.get("plan"),
                "question": request.get("question"),
                "missing": request.get("missing", []),
                "why_needed": request.get("why_needed", ""),
                "example": request.get("example", ""),
                "usage": request.get("usage", {}),
                "read_only": True,
                "hidden_chain_of_thought_stored": False,
            },
        )
    return request


def confirm(service, run_id, request_id, *, anomaly_method=None):
    with service.store.atomic():
        run = service.get(run_id)
        request = run["state"].get("stage_request", {})
        if (request.get("id") != request_id or request.get("status") != "ready"
                or request.get("stage") != run["stage"]):
            raise ValueError("Refresh and confirm the current validated request")
        output, assigned, evidence = evaluate(service, run, request["plan"], request["allow_lookahead"])
        if evidence != request["evidence"] or fingerprint(output, assigned) != request["fingerprint"]:
            raise ValueError("Inputs changed. Preview the instruction again.")
        _record(service, run, "stage_instruction_confirmed", {**request, "status": "confirmed"})
        if run["stage"] == SOURCE:
            service.approve_sources(run_id, list(assigned.unique()), actor=current_analyst(),
                                    comment=request["instruction"], scheduled=(output, assigned))
        else:
            service.build_candidate(run_id, method="dated_plan", scheduled=output,
                                    allow_lookahead=request["allow_lookahead"], anomaly_method=anomaly_method)
