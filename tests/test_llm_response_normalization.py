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
