import json

import pytest

from stratflow.services.llm_responses import normalize_response, parse_normalized_json


@pytest.mark.parametrize("value", [
    {"future": {"schema": [1, True, None]}},
    ["new", "shape", 3],
    "plain JSON string",
    42,
    True,
    None,
])
def test_any_json_shape_is_normalized_without_rewriting_raw(value):
    raw = json.dumps(value)
    result = normalize_response(raw)
    assert result["raw_response"] == raw
    assert result["normalized_response"] == value


def test_fenced_json_is_normalized_any_shape():
    raw = '```json\n[{"method":"new_method","options":{"a":1}}]\n```'
    assert parse_normalized_json(raw) == [{"method": "new_method", "options": {"a": 1}}]


def test_invalid_json_retains_raw_and_reports_no_normalization():
    raw = '{"incomplete":'
    result = normalize_response(raw)
    assert result["raw_response"] == raw
    assert result["normalized_response"] is None


def test_embedded_json_object_is_normalized_without_external_prose():
    raw = 'Analysis result:\n{"action":"final","recommendation":"Bloomberg_SIM"}\nEnd.'
    assert parse_normalized_json(raw) == {
        "action": "final", "recommendation": "Bloomberg_SIM"
    }


def test_multiple_embedded_json_values_remain_invalid():
    raw = '{"action":"final"} plus {"recommendation":"Bloomberg_SIM"}'
    with pytest.raises(json.JSONDecodeError):
        parse_normalized_json(raw)


def test_construction_markdown_identifies_one_allowlisted_source():
    from stratflow.services.llm_responses import parse_construction_markdown
    raw = "# Time Series ReAct Source Review\n**Recommend for human approval:** `EQUITY__Bloomberg_SIM`"
    parsed = parse_construction_markdown(raw, ["EQUITY__Bloomberg_SIM", "EQUITY__Refinitiv_SIM"])
    assert parsed["action"] == "final"
    assert parsed["recommendation"] == "EQUITY__Bloomberg_SIM"
    assert parsed["confidence"] == "low"
    assert "provider_returned_markdown_instead_of_json" in parsed["risk_flags"]


def test_construction_markdown_rejects_multiple_sources():
    from stratflow.services.llm_responses import parse_construction_markdown
    raw = "Recommend Bloomberg or Refinitiv"
    with pytest.raises(ValueError, match="exactly one"):
        parse_construction_markdown(raw, ["Bloomberg", "Refinitiv"])
