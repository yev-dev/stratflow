"""Generic raw/normalized representation helpers for LLM responses."""
from __future__ import annotations

import json
import re
from typing import Any


def parse_normalized_json(raw: str) -> Any:
    """Parse any valid JSON value, including fenced JSON, without reshaping it."""
    value = str(raw).strip()
    if value.startswith("```"):
        value = re.sub(
            r"^```(?:json)?\s*|\s*```$", "", value, flags=re.IGNORECASE
        ).strip()
    return json.loads(value)


def normalize_response(raw: str, value: Any | None = None) -> dict[str, Any]:
    """Build a durable raw/normalized pair; raw text is always retained exactly."""
    normalized = value
    if normalized is None:
        try:
            normalized = parse_normalized_json(raw)
        except (json.JSONDecodeError, TypeError, ValueError):
            normalized = None
    return {"raw_response": str(raw), "normalized_response": normalized}
