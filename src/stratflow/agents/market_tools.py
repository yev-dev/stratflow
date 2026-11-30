"""Market data retrieval tools with safe parameters and optional chart creation."""

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

from stratflow.config import AppConfig
from stratflow.market_data import (MarketDataQuery, create_market_data_provider,
                                tickers_from_prompt)
from stratflow.market_data.charts import build_market_chart

from .contracts import ResearchToolService, ToolExecution, ToolInvocation


class MarketDataToolService(ResearchToolService):
    descriptions = {
        "get_market_latest": "Retrieve latest available daily closing prices for ticker symbols",
        "get_market_history": "Retrieve historical OHLCV prices for ticker symbols",
        "get_market_fundamentals": "Retrieve company market caps, financial ratios and sector fundamentals",
    }
    processors = ("data_insights", "time_series")
    _actions = {"get_market_latest": "latest", "get_market_history": "historical",
                "get_market_fundamentals": "fundamentals"}

    def __init__(self, config: AppConfig, *, provider_factory=create_market_data_provider):
        self.config = config
        self.provider_factory = provider_factory

    def execute(self, name: str, invocation: ToolInvocation) -> ToolExecution:
        if name not in self._actions:
            raise ValueError(f"Unknown market data tool: {name}")
        query = invocation.market_query
        if query is None:
            candidates = tickers_from_prompt(invocation.prompt)
            if not candidates:
                return ToolExecution(name, "No valid tickers found. Specify tickers like $AAPL, $MSFT "
                                     "or enter them in the dashboard's ticker field.")
            query = MarketDataQuery(action=self._actions[name], tickers=candidates,
                                    provider=self.config.market_data.provider,
                                    interval=self.config.market_data.default_interval)
        elif query.action != self._actions[name]:
            raise ValueError("Requested market data tool and action disagree")
        if len(query.tickers) > self.config.market_data.max_tickers:
            raise ValueError("Requested too many tickers")
        if query.start:
            start = pd.Timestamp(query.start)
            end = pd.Timestamp(query.end) if query.end else pd.Timestamp.now(tz="UTC")
            start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
            end = end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")
            if (end - start).days > self.config.market_data.max_history_days:
                raise ValueError("Requested market history exceeds configured maximum duration")
        if query.action == "historical" and query.start is None:
            # Both Yahoo and SQLite honor the bounded default lookback.
            start = (datetime.now(UTC) - timedelta(days=365)).date().isoformat()
            query = MarketDataQuery(**{**query.__dict__, "start": start})

        with self.provider_factory(self.config.market_data, self.config.database,
                                   provider=query.provider) as service:
            if query.action == "latest":
                result = service.latest(query.tickers)
            elif query.action == "historical":
                result = service.historical(query.tickers, start=query.start,
                                            end=query.end, interval=query.interval)
            else:
                result = service.fundamentals(query.tickers)
        chart = build_market_chart(result, query, invocation.prompt)
        # LLM sees a bounded summary. Full rows remain available for charts and UI.
        if result.action == "historical":
            # Surface recent evidence from *every* ticker, not just the final
            # ticker in a concatenated multi-symbol DataFrame.
            recent = [part.tail(5) for _, part in result.frame.groupby("ticker")]
            sample_frame = pd.concat(recent, ignore_index=True)
        else:
            sample_frame = result.frame.head(30)
        sample = sample_frame.to_string(index=False, max_cols=12)
        stats = ""
        if result.action == "historical":
            changes = []
            for ticker, frame in result.frame.groupby("ticker"):
                closes = frame.sort_values("timestamp")["close"].dropna()
                if len(closes) > 1 and np.isfinite(closes.iloc[0]) and closes.iloc[0] != 0:
                    movement = (closes.iloc[-1] / closes.iloc[0] - 1) * 100
                    changes.append(f"{ticker}: first {closes.iloc[0]:.4g}, last "
                                   f"{closes.iloc[-1]:.4g}, change {movement:.2f}%")
            if changes:
                stats = "\nWhole-period observed price changes (not total returns): " + "; ".join(changes)
        text = (f"Market data source: {result.provider}; action: {result.action}; "
                f"tickers: {', '.join(query.tickers)}; rows: {len(result.frame)}. "
                "Latest means latest available bar, not a real-time quote. "
                "Dates and prices are provider-reported and should be independently checked.\n"
                f"{sample}{stats}")
        if result.warnings:
            text += "\nWarnings: " + "; ".join(result.warnings)
        return ToolExecution(name, text, market_data=result, chart=chart)
