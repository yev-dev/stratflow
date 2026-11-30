"""Python 3.11 compatible offline checks for templates and multi-file construction inputs."""
from dataclasses import replace
from datetime import date
from io import BytesIO

import pandas as pd
import pytest

from stratflow.agents.templates import (custom_template, load_agent_templates,
                                     normalize_prompt, render_agent_prompt)
from stratflow.config import ConstructionSettings, load_app_config
from stratflow.services.multi_series import read_time_series_files
from stratflow.agents.react import ConstructionContextBuilder


def _csv(name, dates, prices):
    return name, pd.DataFrame({"date": dates, "value": prices}).to_csv(index=False).encode()


def test_templates_infer_custom_fields_and_strictly_render():
    item = custom_template("Compare ${asset} from {{ start_date }} to ${end_date}.")
    assert item.variables == ("asset", "start_date", "end_date")
    assert item.fields["start_date"].type == "date"
    assert item.render({"asset": "AAPL", "start_date": "2026-01-01", "end_date": "2026-02-02"}) == (
        "Compare AAPL from 2026-01-01 to 2026-02-02.")
    with pytest.raises(ValueError, match="not supplied"):
        item.render({"asset": "EQ1"})
    with pytest.raises(ValueError, match="start_date"):
        item.render({"asset": "EQ1", "start_date": "2026-02-02", "end_date": "2026-01-01"})


@pytest.mark.parametrize("template", [
    "{% for x in a %}{{ x }}{% endfor %}",
    "{{ __import__('os').system('whoami') }}",
    "{{ data.secret }}",
    "{{ value | safe }}",
    "${bad-field}",
])
def test_jinja_executable_or_malformed_placeholders_are_blocked(template):
    with pytest.raises(ValueError):
        normalize_prompt(template)


def test_shared_library_scopes_and_cli_rendering():
    time = load_agent_templates(scope="time_series")
    insights = load_agent_templates(scope="data_insights")
    assert "construction_review" in time
    assert "research_comparison" in insights
    assert "research_comparison" not in time
    assert "construction_review" not in insights
    rendered = render_agent_prompt(
        template="construction_review",
        values={"asset": "SPY", "start_date": "2026-01-01", "end_date": "2026-02-01"},
    )
    assert "SPY" in rendered and "{{" not in rendered


def test_profile_switches_are_independent_and_validate():
    cfg = load_app_config()
    assert cfg.construction.rl_enabled is False
    assert cfg.construction.rag_anomaly_enabled is True
    assert cfg.construction.anomaly_method == "statistical"
    assert cfg.construction.anomaly_enabled is True
    assert cfg.construction.llm_context_enabled is True  # dev.yaml intentionally enables the guidance UI
    with pytest.raises(ValueError, match="max_agent_steps"):
        ConstructionSettings(max_agent_steps=99)


def test_multi_csv_calendar_outer_inner_and_target_isolation():
    files = [
        _csv("EQUITY.csv", ["2026-01-01", "2026-01-02", "2026-01-03"], [100, None, 102]),
        _csv("SP500.csv", ["2026-01-02", "2026-01-03", "2026-01-04"], [50, 51, 52]),
    ]
    outer = read_time_series_files(files)
    assert outer.frame.shape == (4, 2)
    assert list(outer.frame.columns) == ["EQUITY", "SP500"]
    assert pd.isna(outer.frame.loc[pd.Timestamp("2026-01-01"), "SP500"])
    inner = read_time_series_files(files, join="inner")
    assert inner.frame.shape == (2, 2)
    assert pd.isna(inner.frame.loc[pd.Timestamp("2026-01-02"), "EQUITY"])


def test_multi_csv_long_and_wide_formats():
    wide = pd.DataFrame({"date": ["2026-01-01", "2026-01-02"],
                         "open": [1, 2], "close": [1.5, 2.5]}).to_csv(index=False).encode()
    frame = read_time_series_files([("quotes.csv", wide)]).frame
    assert list(frame.columns) == ["quotes.open", "quotes.close"]
    long = pd.DataFrame({"date": ["2026-01-01", "2026-01-01"],
                         "ticker": ["SPY", "MSFT"], "value": [11, 12]}).to_csv(index=False).encode()
    assert set(read_time_series_files([("market.csv", long)]).frame.columns) == {"SPY", "MSFT"}


def test_multi_csv_rejects_repeated_calendar_and_columns():
    duplicate_dates = _csv("A.csv", ["2026-01-01", "2026-01-01"], [1, 2])
    with pytest.raises(ValueError, match="duplicate"):
        read_time_series_files([duplicate_dates])
    with pytest.raises(ValueError, match="Repeated asset"):
        read_time_series_files([_csv("A.csv", ["2026-01-01"], [1]),
                                _csv("A.csv", ["2026-01-01"], [2])])


def test_no_llm_context_uses_numerical_evidence():
    cfg = load_app_config()
    cfg = replace(cfg, construction=replace(cfg.construction, llm_context_enabled=False))
    series = pd.Series([100, 101, None, 103, 102, 104],
                       index=pd.date_range("2026-01-01", periods=6), name="EQ1")
    report = ConstructionContextBuilder(cfg).run("Explain missingness", series=series)
    assert report.model_used is False
    assert "missing=1" in report.text
    assert "EQ1" in report.text


def test_llm_off_means_no_react_model_calls():
    cfg = load_app_config()
    cfg = replace(cfg, construction=replace(cfg.construction, react_enabled=True,
                                             llm_context_enabled=False))
    class FailingClient:
        def request(self, *_args):
            raise AssertionError("LLM must remain disabled")
    series = pd.Series([1., 2., 3.], index=pd.date_range("2026-01-01", periods=3))
    report = ConstructionContextBuilder(cfg, llm=FailingClient()).run(
        "Review observations", series=series)
    assert report.model_used is False


def test_nondefault_template_path_fails_instead_of_falling_back():
    from stratflow.config import AgentTemplateSettings
    with pytest.raises(FileNotFoundError):
        load_agent_templates(AgentTemplateSettings(library_path="config/unknown_custom.yaml"))


def test_construction_flags_guard_rl_and_rag_without_calling_models():
    pytest.importorskip("langgraph")
    from stratflow.services import TimeSeriesConstructionService
    cfg = load_app_config()
    cfg = replace(cfg, construction=replace(cfg.construction, rag_anomaly_enabled=False))
    source = pd.Series([100.0, 101.0, 102.0, 104.0],
                       index=pd.bdate_range("2026-01-01", periods=4))
    service = TimeSeriesConstructionService(cfg)
    with pytest.raises(ValueError, match="RL construction is disabled"):
        service.run(source, gap_method="rl")
    with pytest.raises(ValueError, match="RAG anomaly features are disabled"):
        service.run(source, anomaly_method="rag")


def test_read_only_react_tool_cycle_with_mock_llm():
    pytest.importorskip("langgraph")
    from stratflow.clients.llm import LLMResponse
    cfg = load_app_config()
    cfg = replace(cfg, construction=replace(cfg.construction,
        llm_context_enabled=True, react_enabled=True, max_agent_steps=2))
    class ScriptedLLM:
        def __init__(self):
            self.calls = 0
        def request(self, _request):
            self.calls += 1
            result = ('{"action": "inspect_data_quality"}' if self.calls == 1
                      else '{"action": "final", "answer": "Two observations were reviewed."}')
            return LLMResponse(text=result, model="test")
    client = ScriptedLLM()
    series = pd.Series([100, 101, 102], index=pd.date_range("2026-01-01", periods=3))
    report = ConstructionContextBuilder(cfg, llm=client).run("Inspect series", series=series)
    assert client.calls == 2
    assert report.model_used
    assert [x.action for x in report.observations] == ["inspect_data_quality"]
    assert "Two observations" in report.text


def test_rejects_infinite_and_invalid_market_prices():
    for value in [float('inf'), 'invalid']:
        file = _csv('bad.csv', ['2026-01-01'], [value])
        with pytest.raises(ValueError, match='(infinite|non-numeric)'):
            read_time_series_files([file])


def test_template_tools_are_constrained_by_scope():
    lib = load_agent_templates(scope='time_series')
    assert lib['construction_review'].tools == ('describe_series', 'inspect_data_quality')
    assert 'compare_benchmarks' in lib['compare_proxies'].tools
    assert 'compare_documents' in load_agent_templates(scope='data_insights')['research_comparison'].tools
