"""Validated numeric controls + separate human/LLM instruction text.

Never evaluate expressions from YAML or prompts. In particular, the temporal
weighting expression is parsed with a fixed grammar, not eval().
"""

import math
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import yaml

from stratflow.config import DEFAULT_LLM_CONFIG_DIR

MetricType = Literal["contextual", "point", "collective"]
_WEIGHTING = re.compile(r"^exponential_decay\(half_life=(\d+(?:\.\d+)?)(m|h|d)\)$")
_NUMERIC_FIELDS = {
    "window_size", "metric_type", "z_score_threshold", "top_k_similar_windows",
    "temporal_weighting", "proxy_mode", "proxy_weights", "instruction",
}


def parse_proxy_weights(spec: str) -> dict[str, float]:
    """Parse NAME=weight pairs; never evaluate expressions in a prompt."""
    if not spec.strip():
        return {}
    result: dict[str, float] = {}
    for entry in spec.split(","):
        match = re.fullmatch(r"\s*([A-Za-z][\w-]{0,49})\s*=\s*"
                             r"(\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*", entry)
        if not match or match.group(1) in result:
            raise ValueError("proxy_weights must contain unique NAME=positive_weight pairs")
        weight = float(match.group(2))
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("Proxy weights must be finite and positive")
        result[match.group(1)] = weight
    if len(result) > 12:
        raise ValueError("A proxy basket supports at most 12 components")
    return result


def half_life_hours(spec: str) -> float | None:
    if spec == "none":
        return None
    match = _WEIGHTING.fullmatch(spec)
    if match is None:
        raise ValueError("temporal_weighting must be none or exponential_decay(half_life=24h)")
    amount = float(match.group(1))
    multiplier = {"m": 1 / 60, "h": 1, "d": 24}[match.group(2)]
    if not 0 < amount * multiplier <= 365 * 24:
        raise ValueError("Half-life must be positive and at most 365 days")
    return amount * multiplier


@dataclass(frozen=True)
class AnomalyInstruction:
    window_size: int = 30
    metric_type: MetricType = "contextual"
    z_score_threshold: float = 3.0
    top_k_similar_windows: int = 4
    temporal_weighting: str = "none"
    proxy_mode: Literal["none", "single", "basket"] = "none"
    proxy_weights: str = ""
    instruction: str = "Compare target subsequences with their historical analogues."

    def __post_init__(self):
        if isinstance(self.window_size, bool) or not isinstance(self.window_size, int):
            raise TypeError("window_size must be an integer")
        if not 5 <= self.window_size <= 1000:
            raise ValueError("window_size must be within [5,1000]")
        if self.metric_type not in ("contextual", "point", "collective"):
            raise ValueError("metric_type must be contextual, point or collective")
        if not 0 < float(self.z_score_threshold) <= 10:
            raise ValueError("z_score_threshold must be in (0,10]")
        if isinstance(self.top_k_similar_windows, bool) or not isinstance(
            self.top_k_similar_windows, int
        ) or not 1 <= self.top_k_similar_windows <= 20:
            raise ValueError("top_k_similar_windows must be an integer in [1,20]")
        half_life_hours(self.temporal_weighting)
        if self.proxy_mode not in ("none", "single", "basket"):
            raise ValueError("proxy_mode must be none, single or basket")
        weights = parse_proxy_weights(self.proxy_weights)
        if self.proxy_mode == "none" and weights:
            raise ValueError("proxy_weights require a proxy_mode")
        if self.proxy_mode == "single" and len(weights) > 1:
            raise ValueError("Single proxy mode accepts at most one weight")
        if self.proxy_mode == "basket" and len(weights) == 1:
            raise ValueError("Basket mode requires at least two weights, or none for equal weights")
        if not isinstance(self.instruction, str) or len(self.instruction) > 4000:
            raise ValueError("instruction must be text of at most 4000 characters")


@dataclass(frozen=True)
class InstructionTemplate:
    name: str
    title: str
    description: str
    parameters: AnomalyInstruction


def load_instruction_library(path: str | Path | None = None) -> dict[str, InstructionTemplate]:
    """Load named, version-controlled investigation profiles."""
    target = Path(path) if path is not None else DEFAULT_LLM_CONFIG_DIR / "anomaly_instructions.yaml"
    payload = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise TypeError("Anomaly instruction library must be a YAML mapping")
    library = {}
    for name, block in payload.items():
        if not isinstance(block, dict) or not isinstance(block.get("parameters"), dict):
            raise TypeError(f"Template {name!r} requires a parameters mapping")
        unknown = set(block["parameters"]) - (_NUMERIC_FIELDS - {"instruction"})
        if unknown:
            raise ValueError(f"Unknown numeric fields in {name}: {sorted(unknown)}")
        params = AnomalyInstruction(**block["parameters"],
                                    instruction=str(block.get("instruction", "")))
        library[name] = InstructionTemplate(
            name, str(block.get("title", name)), str(block.get("description", "")), params,
        )
    return library


def format_instruction_block(parameters: AnomalyInstruction) -> str:
    """Editable syntax shared by templates, CLI, dashboard and audit outputs."""
    return ("[ANOMALY_DETECTION_PARAMETERS]\n"
            f"- window_size: {parameters.window_size}\n"
            f"- metric_type: {parameters.metric_type}\n"
            f"- z_score_threshold: {parameters.z_score_threshold}\n"
            f"- top_k_similar_windows: {parameters.top_k_similar_windows}\n"
            f"- temporal_weighting: {parameters.temporal_weighting}\n"
            f"- proxy_mode: {parameters.proxy_mode}\n"
            f"- proxy_weights: {parameters.proxy_weights}\n"
            f"- instruction: {parameters.instruction}\n")


def parse_instruction_block(text: str, *, base: AnomalyInstruction | None = None,
                            ) -> AnomalyInstruction:
    """Parse a bounded directive block or use plain text as narrative-only guidance.

    Unknown key names and out-of-range parameters fail closed. Instructions do
    not run as code or mutate model thresholds after calibration.
    """
    current = base or AnomalyInstruction()
    if not text.strip():
        return current
    if not text.lstrip().startswith("[ANOMALY_DETECTION_PARAMETERS]"):
        return replace(current, instruction=text.strip())
    lines = text.strip().splitlines()[1:]
    values: dict[str, str] = {}
    active = None
    for line in lines:
        match = re.match(r"^\s*-\s+([a-z_]+):\s*(.*)$", line)
        if match:
            active = match.group(1)
            if active not in _NUMERIC_FIELDS:
                raise ValueError(f"Unknown parameter: {active}")
            if active in values:
                raise ValueError(f"Duplicate parameter: {active}")
            values[active] = match.group(2)
        elif active == "instruction" and line.strip():
            values[active] += " " + line.strip()
        elif line.strip():
            raise ValueError(f"Unexpected instruction line: {line[:80]}")
    converted = {}
    for key, value in values.items():
        if key in {"window_size", "top_k_similar_windows"}:
            if not re.fullmatch(r"\d+", value):
                raise ValueError(f"{key} must be a non-negative integer")
            converted[key] = int(value)
        elif key == "z_score_threshold":
            converted[key] = float(value)
        else:
            converted[key] = value.strip()
    return replace(current, **converted)
