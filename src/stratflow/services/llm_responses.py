"""Generic raw/normalized representation helpers for LLM responses."""
from __future__ import annotations

import json
import re
from typing import Any


def parse_normalized_json(raw: str) -> Any:
    """Parse JSON, fenced JSON, or a single JSON value embedded in surrounding text."""
    value = str(raw).strip()
    if value.startswith("```"):
        value = re.sub(
            r"^```(?:json)?\s*|\s*```$", "", value, flags=re.IGNORECASE
        ).strip()

    try:
        return json.loads(value)
    except json.JSONDecodeError:
        matches: list[str] = []
        pairs = {"{": "}", "[": "]"}
        for start, char in enumerate(value):
            if char not in pairs:
                continue
            stack = [pairs[char]]
            in_string = False
            escaped = False
            for end in range(start + 1, len(value)):
                current = value[end]
                if in_string:
                    if escaped:
                        escaped = False
                    elif current == "\\":
                        escaped = True
                    elif current == '"':
                        in_string = False
                    continue
                if current == '"':
                    in_string = True
                elif current in pairs:
                    stack.append(pairs[current])
                elif current in ("}", "]"):
                    if not stack or current != stack[-1]:
                        break
                    stack.pop()
                    if not stack:
                        candidate = value[start:end + 1]
                        try:
                            json.loads(candidate)
                            matches.append(candidate)
                        except json.JSONDecodeError:
                            pass
                        break
        if len(matches) == 1:
            return json.loads(matches[0])
        raise


def normalize_response(raw: str, value: Any | None = None) -> dict[str, Any]:
    """Build a durable raw/normalized pair; raw text is always retained exactly."""
    normalized = value
    if normalized is None:
        try:
            normalized = parse_normalized_json(raw)
        except (json.JSONDecodeError, TypeError, ValueError):
            normalized = None
    return {"raw_response": str(raw), "normalized_response": normalized}


def parse_construction_markdown(raw: str, allowed: list[str]) -> dict[str, Any]:
    """Convert a Markdown recommendation into a bounded final action safely."""
    text = str(raw).strip()
    if not text:
        raise ValueError("Empty construction response")

    matches = [source for source in allowed if source in text]
    if len(matches) != 1:
        raise ValueError("Markdown response must identify exactly one allowed recommendation")

    recommendation = matches[0]
    rationale_match = re.search(r"(?im)^\s*\*{0,2}Rationale\*{0,2}:\s*(.+?)(?:\n|$)", text)
    rationale = rationale_match.group(1).strip() if rationale_match else ""
    if not rationale:
        rationale = "Responded in Markdown; selected the single allowlisted recommendation."

    return {
        "action": "final",
        "recommendation": recommendation,
        "rationale": rationale,
        "confidence": "low",
        "risk_flags": ["provider_returned_markdown_instead_of_json"],
        "next_stage": "source_approval",
        "human_action": "Confirm the source priority and continue to gap filling",
    }
