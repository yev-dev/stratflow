"""Validated template grammar, control boundaries and downstream compatibility."""

import pytest

from stratflow.anomaly_rag.instructions import (
    AnomalyInstruction,
    format_instruction_block,
    half_life_hours,
    load_instruction_library,
    parse_instruction_block,
)


def test_instruction_library_covers_market_and_hourly_use_cases():
    templates = load_instruction_library()
    assert {"hourly_contextual", "fx_spot", "fx_volatility", "equity_prices",
            "equity_volatility", "bond_prices"}.issubset(templates)
    for name, value in templates.items():
        formatted = format_instruction_block(value.parameters)
        assert parse_instruction_block(formatted) == value.parameters, name


def test_custom_prompt_changes_narrative_not_numeric_parameters():
    original = AnomalyInstruction(window_size=168, z_score_threshold=3.0)
    edited = parse_instruction_block("Explain why this resembles stale FX ticks", base=original)
    assert edited.window_size == 168
    assert edited.z_score_threshold == 3.0
    assert "stale FX" in edited.instruction


def test_structured_override_changes_only_specified_controls():
    base = AnomalyInstruction(window_size=168, metric_type="contextual")
    block = """[ANOMALY_DETECTION_PARAMETERS]
    - top_k_similar_windows: 6
    - z_score_threshold: 2.8
    - temporal_weighting: exponential_decay(half_life=24h)
    - instruction: Compare with nearest historical windows.
      Explain confirmed context, not fabricated causes.
    """
    result = parse_instruction_block(block, base=base)
    assert result.window_size == 168
    assert result.top_k_similar_windows == 6
    assert result.z_score_threshold == 2.8
    assert "fabricated" in result.instruction
    assert half_life_hours(result.temporal_weighting) == 24


@pytest.mark.parametrize("invalid", [
    "[ANOMALY_DETECTION_PARAMETERS]\n- secret_tool: os.system('ls')",
    "[ANOMALY_DETECTION_PARAMETERS]\n- window_size: __import__('os')",
    "[ANOMALY_DETECTION_PARAMETERS]\n- window_size: 0",
    "[ANOMALY_DETECTION_PARAMETERS]\n- metric_type: arbitrary",
    "[ANOMALY_DETECTION_PARAMETERS]\n- z_score_threshold: -2",
    "[ANOMALY_DETECTION_PARAMETERS]\n- top_k_similar_windows: 10000",
    "[ANOMALY_DETECTION_PARAMETERS]\n- temporal_weighting: eval(x)",
    "[ANOMALY_DETECTION_PARAMETERS]\n- window_size: 30\n- window_size: 40",
])
def test_bad_instructions_fail_closed(invalid):
    with pytest.raises((ValueError, TypeError)):
        parse_instruction_block(invalid)


def test_half_life_uses_time_not_observation_count():
    assert half_life_hours("exponential_decay(half_life=1d)") == 24
    assert half_life_hours("exponential_decay(half_life=30m)") == 0.5
    assert half_life_hours("none") is None
    with pytest.raises(ValueError):
        half_life_hours("exponential_decay(half_life=0h)")
