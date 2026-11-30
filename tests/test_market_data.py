"""Offline provider parity, extension registration, charting and report exports."""

import io
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from docx import Document

from stratflow.agents import (ResearchToolService, ToolExecution, ToolInvocation,
                           register_tool_service)
from stratflow.clients.embedding import EmbeddingClient
from stratflow.clients.llm import LLMClient
from stratflow.config import load_app_config
from stratflow.db.factory import create_db_store
from stratflow.market_data import (MarketDataQuery, cache_market_data,
                                create_market_data_provider, market_query_from_prompt,
                                parse_tickers, register_market_data_provider, seed_market_demo)
from stratflow.market_data.charts import build_market_chart
from stratflow.market_data.providers import YahooMarketDataProvider
from stratflow.processor.workflows import ProcessorResult, create_processor
from stratflow.reporting import render_answer_report, save_answer_reports
from stratflow.visualization.market_charts import save_market_chart


@pytest.fixture
def cfg(monkeypatch, tmp_path):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("STRATFLOW_PROFILE", raising=False)
    return load_app_config(profile="dev")


def test_local_provider_history_latest_fundamentals_and_pie(cfg, tmp_path):
    with create_db_store(cfg.database) as store:
        seed_market_demo(store, periods=75)
    with create_market_data_provider(cfg.market_data, cfg.database) as provider:
        latest = provider.latest(("ALFA", "BETA"))
        history = provider.historical(("ALFA", "BETA"), interval="1wk")
        fundamentals = provider.fundamentals(("ALFA", "BETA", "GAMMA"))
    assert len(latest.frame) == 2
    assert latest.frame["timestamp"].notna().all()
    assert history.frame.groupby("ticker").size().min() >= 5
    assert set(fundamentals.frame["ticker"]) == {"ALFA", "BETA", "GAMMA"}
    line = build_market_chart(history, MarketDataQuery(
        "historical", ("ALFA", "BETA"), chart="line"))
    pie = build_market_chart(fundamentals, MarketDataQuery(
        "fundamentals", ("ALFA", "BETA", "GAMMA"), chart="pie"))
    assert line.kind == "line" and pie.kind == "pie"
    assert save_market_chart(line, tmp_path / "history.png").stat().st_size > 1000
    assert save_market_chart(pie, tmp_path / "caps.png").stat().st_size > 1000
    with pytest.raises(ValueError, match="Pie charts use fundamentals"):
        build_market_chart(history, MarketDataQuery("historical", ("ALFA",), chart="pie"))


def test_local_provider_can_read_existing_timeseries_id(cfg):
    with create_db_store(cfg.database) as store:
        store.upsert_series("EURUSD_SPOT", pd.Series(
            [1.10, 1.11], index=pd.date_range("2026-04-01", periods=2, tz="UTC")))
    with create_market_data_provider(cfg.market_data, cfg.database) as provider:
        latest = provider.latest(("EURUSD_SPOT",))
    assert latest.frame.iloc[0]["close"] == 1.11


def test_market_data_queries_validate_tickers_and_prompt_routing():
    assert parse_tickers("$AAPL, msft, AAPL") == ("AAPL", "MSFT")
    for invalid in ("AAPL;DROP", "https://example.com", "../../../etc/passwd"):
        with pytest.raises(ValueError):
            parse_tickers(invalid)
    query = market_query_from_prompt("Draw a line chart of historical prices for $AAPL and $MSFT")
    assert query and query.action == "historical"
    assert query.tickers == ("AAPL", "MSFT")
    query = market_query_from_prompt("Pie chart of market cap for $AAPL and $MSFT")
    assert query and query.action == "fundamentals"
    assert market_query_from_prompt("Summarise research note about AAPL") is None


class _FakeTicker:
    def __init__(self, ticker):
        self.ticker = ticker
        self.info = {"marketCap": 250_000, "trailingPE": 21.2,
                     "sector": "Technology", "currency": "USD"}

    def history(self, **_kwargs):
        index = pd.date_range("2026-01-01", periods=4, tz="America/New_York")
        return pd.DataFrame({"Open": [100, 102, 101, 103],
                             "High": [103, 103, 104, 105],
                             "Low": [99, 99, 100, 101],
                             "Close": [102, 101, 103, 104],
                             "Volume": [10, 11, 12, 13]}, index=index)


def test_mock_yahoo_contract_and_explicit_cache(cfg):
    yahoo = YahooMarketDataProvider(yfinance_module=SimpleNamespace(Ticker=_FakeTicker))
    result = yahoo.historical(("AAPL", "MSFT"), start="2026-01-01", end="2026-01-04")
    assert len(result.frame) == 8
    assert str(result.frame["timestamp"].dt.tz) == "UTC"
    assert yahoo.latest(("AAPL",)).frame.iloc[0]["close"] == 104
    fundamentals = yahoo.fundamentals(("AAPL", "MSFT"))
    assert fundamentals.frame.iloc[0]["market_cap"] == 250_000
    with create_db_store(cfg.database) as store:
        assert cache_market_data(store, result) == 8
        assert cache_market_data(store, fundamentals) == 2
    with create_market_data_provider(cfg.market_data, cfg.database) as local:
        assert local.latest(("AAPL", "MSFT")).frame.shape[0] == 2
        assert len(local.fundamentals(("AAPL", "MSFT")).frame) == 2
        assert len(local.historical(("AAPL",), start="2026-01-01",
                                    end="2026-01-04").frame) == 4


def test_provider_factory_can_register_future_adapter(cfg):
    class CustomAdapter(YahooMarketDataProvider):
        pass

    register_market_data_provider("mock_vendor_test", lambda settings, db: (
        YahooMarketDataProvider(yfinance_module=SimpleNamespace(Ticker=_FakeTicker))))
    with create_market_data_provider(cfg.market_data, cfg.database,
                                     provider="mock_vendor_test") as provider:
        assert provider.fundamentals(("AAPL",)).frame.iloc[0]["market_cap"] == 250_000
    with pytest.raises(ValueError, match="name must be new"):
        register_market_data_provider("mock_vendor_test", lambda s, d: CustomAdapter())


class _Embeddings(EmbeddingClient):
    def embed_documents(self, texts):
        return np.ones((len(texts), 3))


def _completion(**kwargs):
    user = kwargs["messages"][-1]["content"]
    content = ('{"tools":["get_custom_signal"]}' if "Return only JSON" in user else
               "Model answer grounded in provider evidence")
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                           usage={})


def test_market_request_uses_langgraph_tool_and_returns_chart(cfg):
    with create_db_store(cfg.database) as store:
        seed_market_demo(store, periods=100)
    llm = LLMClient(cfg.llm, completion_fn=_completion)
    with create_processor("data_insights", cfg, llm=llm, embeddings=_Embeddings()) as worker:
        result = worker.run("Plot historical prices of $ALFA and $BETA")
    assert result.tools == ("get_market_history",)
    assert result.charts and result.charts[0].kind == "line"
    assert result.market_data and result.market_data[0].provider == "local"
    assert "Model answer" in result.answer


def test_custom_tool_service_injected_into_langgraph(cfg):
    class CustomSignal(ResearchToolService):
        descriptions = {"get_custom_signal": "Read a hypothetical desk signal"}
        processors = ("data_insights",)

        def execute(self, name, invocation: ToolInvocation) -> ToolExecution:
            assert invocation.prompt == "What is the custom signal?"
            return ToolExecution(name, "Simulated desk signal is neutral")

    llm = LLMClient(cfg.llm, completion_fn=_completion)
    with create_processor("data_insights", cfg, llm=llm, embeddings=_Embeddings(),
                          tool_services=(CustomSignal(),)) as worker:
        result = worker.run("What is the custom signal?")
    assert result.tools == ("get_custom_signal",)
    assert "Model answer" in result.answer


def test_tool_service_factory_loads_registered_extension(cfg, monkeypatch):
    from stratflow.agents import factory as tool_factory

    monkeypatch.setattr(tool_factory, "_TOOL_SERVICES", dict(tool_factory._TOOL_SERVICES))

    class ExtraService(ResearchToolService):
        descriptions = {"get_custom_signal": "Retrieve an approved research signal"}

        def execute(self, name, invocation):
            return ToolExecution(name, "Approved signal is neutral")

    register_tool_service("approved_signal_test", lambda _config: ExtraService())
    with pytest.raises(ValueError, match="name must be new"):
        register_tool_service("approved_signal_test", lambda _config: ExtraService())
    llm = LLMClient(cfg.llm, completion_fn=_completion)
    with create_processor("data_insights", cfg, llm=llm, embeddings=_Embeddings()) as worker:
        result = worker.run("What is the custom signal?")
    assert result.tools == ("get_custom_signal",)


def test_export_answer_word_pdf_with_numeric_chart(cfg, tmp_path):
    with create_db_store(cfg.database) as store:
        seed_market_demo(store, periods=50)
    with create_market_data_provider(cfg.market_data, cfg.database) as local:
        history = local.historical(("ALFA", "BETA"))
    query = MarketDataQuery("historical", ("ALFA", "BETA"), chart="line")
    chart = build_market_chart(history, query)
    result = ProcessorResult("The two prices have changed over time.", "data_insights",
                             "test-model", ("get_market_history",),
                             market_data=(history,), charts=(chart,))
    word = render_answer_report(result, "Plot two prices", format="docx")
    pdf = render_answer_report(result, "Plot two prices", format="pdf")
    assert pdf.startswith(b"%PDF") and len(pdf) > 9000
    assert len(word) > 9000
    doc = Document(io.BytesIO(word))
    assert any("Generated answer" in p.text for p in doc.paragraphs)
    assert any("The two prices" in p.text for p in doc.paragraphs)
    assert len(doc.inline_shapes) == 1
    saved = save_answer_reports(result, "Plot two prices",
                                destination=tmp_path / "answer", format="both")
    assert {p.suffix for p in saved} == {".docx", ".pdf"}
