# Market data retrieval, injectable LLM tools and answer reports

## What is implemented

`stratflow` provides two independent extension points:

1. **Market data adapter factory** (`stratflow.market_data`): `MarketDataProvider` implements
   `latest(tickers)`, `historical(tickers, start, end, interval)`, and
   `fundamentals(tickers)` and returns a `MarketDataResult` with a normalized
   pandas DataFrame and provider identity. Built-in adapters are **local** (SQLite,
   fully offline) and **yahoo** (`yfinance`, optional extra).
2. **LangGraph tool services** (`stratflow.agents`): implement `ResearchToolService`
   and inject a trusted instance through `create_processor(..., tool_services=(...))`.
   The planner sees registered descriptions, but only the registered Python
   implementation runs. User/LLM text cannot inject arbitrary Python code.

`MarketDataToolService` exposes three read-only tools:

| Tool | Returns | Notes |
| --- | --- | --- |
| `get_market_latest` | Last available daily OHLCV bar per ticker | **Not a live/executable quote** |
| `get_market_history` | Time-stamped OHLCV observations | Inclusive requested end date; optional daily/weekly/monthly frequency |
| `get_market_fundamentals` | Market cap, trailing/forward P/E, sector, revenue and selected ratios | Vendor fields may be missing or stale |

All tools preserve source labels, prohibit unbounded symbol counts, validate
tickers, and use strict argument types. Market data and document retrieval can
be combined in one Data Insights workflow by selecting a document category.
The local adapter reads the `market:TICKER:close` (and optional OHLCV) series
namespace, with a fallback to a previously stored series whose ID equals the
requested ticker (for example `EURUSD_SPOT`). Fundamental snapshots are stored
in a separate SQLite table.

## Starting without internet access

```bash
conda activate start_flow
python -m pip install -e '.[dev,notebooks,reporting,market_data]'

# Four fictional instruments with deterministic, synthetic prices/fundamentals:
stratflow --market-seed-demo
stratflow --market-action historical --market-provider local --tickers ALFA,BETA \
  --market-chart line --market-chart-output ~/stratflow/reports/synthetic_prices.png
stratflow --market-action fundamentals --market-provider local --tickers ALFA,BETA,GAMMA \
  --market-chart pie --market-metric market_cap \
  --market-chart-output ~/stratflow/reports/synthetic_cap_share.png
```

Run the Streamlit dashboard and open **Data Insights → Market data tools**.
Choose the **local** provider, enter `ALFA,BETA` and ask:

> Draw a line chart of their historical prices and explain the differences.

The graph is built from numeric records, not from model-supplied plotting code.
The LLM can describe retrieved values, but cannot alter them.

## Yahoo Finance (research/educational use)

```bash
stratflow --market-action latest --market-provider yahoo --tickers AAPL,MSFT
stratflow --market-action historical --market-provider yahoo --tickers AAPL,MSFT \
  --market-start 2025-01-01 --market-end 2025-12-31 --market-chart line \
  --market-chart-output ~/stratflow/reports/apple_msft.png
stratflow --market-action fundamentals --market-provider yahoo --tickers AAPL,MSFT \
  --market-chart pie --market-metric market_cap

# Persist an explicit vendor snapshot to the local SQLite store (off by default):
stratflow --market-action historical --market-provider yahoo --tickers AAPL \
  --market-cache
```

**Important:** `yfinance` is not affiliated with Yahoo. The library's own
documentation says its Yahoo API usage is intended for personal, research or
educational contexts and points to Yahoo's terms of use. Verify your rights
before commercial use, redistribution or retaining any data. Timestamps,
historical adjustments, time zones, latency, availability and fundamental
completeness must be checked against an approved source before making trading
or risk-management decisions. No ingestion or caching occurs automatically.

## Extending the market-data provider factory

```python
from stratflow.market_data import MarketDataProvider, MarketDataResult, register_market_data_provider

class ApprovedProvider(MarketDataProvider):
    def latest(self, tickers) -> MarketDataResult:
        ...  # Return normalized OHLCV DataFrame, timestamp and source label

    def historical(self, tickers, *, start=None, end=None, interval="1d") -> MarketDataResult:
        ...

    def fundamentals(self, tickers) -> MarketDataResult:
        ...

register_market_data_provider("approved_feed", lambda market_settings, db_settings:
                              ApprovedProvider())
```

The factory can then select `provider: approved_feed` in a YAML profile or
`--market-provider approved_feed` from CLI without altering the dashboard,
LangGraph processor or charts. Register only trusted Python adapters at startup.

## Injecting a new LLM tool service

```python
from stratflow.agents import ResearchToolService, ToolExecution, ToolInvocation
from stratflow.agents import register_tool_service
from stratflow.processor.workflows import create_processor

class MyValidatedRiskTool(ResearchToolService):
    descriptions = {"get_approved_risk_score": "Return a validated risk score"}
    processors = ("data_insights",)

    def execute(self, name: str, invocation: ToolInvocation) -> ToolExecution:
        if name != "get_approved_risk_score":
            raise ValueError("Unknown operation")
        # Fetch/validate data here; do not execute LLM-generated code or SQL.
        return ToolExecution(name, "Approved risk score = 0.42; as of ...")

with create_processor("data_insights", config,
                      tool_services=(MyValidatedRiskTool(),)) as worker:
    result = worker.run("Explain the approved risk score")

# Alternatively, register a trusted builder once when your application starts:
register_tool_service("approved_risk", lambda settings: MyValidatedRiskTool())
# Subsequent processors load registered services automatically.
```

This is explicit dependency injection; the planner can select names only from
registered services. Providers own authorization, cache policy, rate limiting,
data mapping and error handling.

## Charts and answer report export

- **Line**: retrieved historical closing prices, drawn with Seaborn/Matplotlib.
  For currencies with different units, do not interpret relative price levels
  without normalizing to returns or common base values first.
- **Pie**: valid *positive* fundamentals (`market_cap`, `total_revenue`) or
  sector counts. A pie chart of nominal stock prices is intentionally blocked:
  their sum has no portfolio interpretation.
- **Word/PDF**: Data Insights → **Export answer** produces complete documents
  with prompt, model, LLM answer, tables, charts and document references.
  The export is built from the recorded result, not a second LLM request.

```bash
# Requires an LLM provider such as local Ollama to be running:
stratflow --ask 'Plot historical prices for $ALFA and $BETA' \
  --market-provider local --tickers ALFA,BETA --market-action historical \
  --market-chart line --answer-report both \
  --report-output ~/stratflow/reports/market_research_answer
```

The generated Word/PDF files and any requested PNG graph are reproducible
artifacts of that individual workflow run. The numerical market observations
are kept separate from narrative generated by the LLM.
