"""Offline SQLite and Yahoo Finance adapters implementing the same contract."""

from datetime import UTC, datetime, timedelta
from typing import Any
import re

import numpy as np
import pandas as pd

from stratflow.db.base import DBStore

from .base import MarketDataProvider, MarketDataResult, parse_tickers

PRICE_FIELDS = ("open", "high", "low", "close", "volume")
FUNDAMENTAL_KEYS = {
    "market_cap": "marketCap", "trailing_pe": "trailingPE",
    "forward_pe": "forwardPE", "price_to_book": "priceToBook",
    "dividend_yield": "dividendYield", "trailing_eps": "trailingEps",
    "total_revenue": "totalRevenue", "net_income": "netIncomeToCommon",
    "sector": "sector", "industry": "industry", "currency": "currency",
    "short_name": "shortName",
}


def _frame(ticker: str, bars: pd.DataFrame) -> pd.DataFrame:
    if bars.empty:
        return pd.DataFrame(columns=["ticker", "timestamp", *PRICE_FIELDS])
    index = pd.DatetimeIndex(pd.to_datetime(bars.index, utc=True))
    data: dict[str, Any] = {"ticker": ticker, "timestamp": index}
    for field in PRICE_FIELDS:
        source = field.capitalize() if field != "volume" else "Volume"
        data[field] = pd.to_numeric(bars[source], errors="coerce").to_numpy(dtype=float) if (
            source in bars.columns) else np.full(len(bars), np.nan)
    return pd.DataFrame(data)


class LocalMarketDataProvider(MarketDataProvider):
    """Reads existing market:{SYMBOL}:{FIELD} series and fundamental snapshots."""

    def __init__(self, store: DBStore, *, owns_store: bool = False):
        self.store = store
        self.owns_store = owns_store

    def historical(self, tickers: tuple[str, ...], *, start: str | None = None,
                   end: str | None = None, interval: str = "1d") -> MarketDataResult:
        parse_tickers(tickers, limit=100)
        if interval not in {"1d", "1wk", "1mo"}:
            raise ValueError("Unsupported market data interval")
        frames = []
        missing = []
        inclusive_end = ((pd.Timestamp(end) + pd.Timedelta(days=1) -
                          pd.Timedelta(microseconds=1)).isoformat()
                         if end and re.fullmatch(r"\d{4}-\d{2}-\d{2}", end) else end)
        for ticker in tickers:
            close = self.store.select_series(f"market:{ticker}:close", start=start,
                                             end=inclusive_end)
            if close.empty:
                # Support series saved by existing stratflow time-series operations,
                # where the series ID itself is the ticker or instrument name.
                close = self.store.select_series(ticker, start=start, end=inclusive_end)
            if close.empty:
                missing.append(ticker)
                continue
            fields = {"close": close}
            for field in PRICE_FIELDS:
                if field != "close":
                    fields[field] = self.store.select_series(
                        f"market:{ticker}:{field}", start=start, end=inclusive_end)
            combined = pd.DataFrame(fields).reindex(close.index)
            combined.index.name = "timestamp"
            if interval != "1d":
                frequency = "W-FRI" if interval == "1wk" else "ME"
                combined = combined.resample(frequency).agg({
                    "open": "first", "high": "max", "low": "min", "close": "last",
                    "volume": "sum",
                }).dropna(subset=["close"])
            combined = combined.reset_index()
            combined.insert(0, "ticker", ticker)
            frames.append(combined)
        if not frames:
            raise ValueError("No local prices found. Seed or cache symbols first")
        return MarketDataResult("historical", "local", pd.concat(frames, ignore_index=True),
                                tuple(f"No stored history for {name}" for name in missing))

    def latest(self, tickers: tuple[str, ...]) -> MarketDataResult:
        history = self.historical(tickers)
        frame = history.frame.sort_values("timestamp").groupby(
            "ticker", sort=False, as_index=False,
        ).tail(1).reset_index(drop=True)
        return MarketDataResult("latest", "local", frame, history.warnings)

    def fundamentals(self, tickers: tuple[str, ...]) -> MarketDataResult:
        rows, missing = [], []
        for ticker in tickers:
            record = self.store.select_fundamentals(ticker)
            if record is None:
                missing.append(ticker)
            else:
                rows.append({"ticker": ticker, **record})
        if not rows:
            raise ValueError("No local fundamentals found. Seed or cache symbols first")
        return MarketDataResult("fundamentals", "local", pd.DataFrame(rows),
                                tuple(f"No stored fundamentals for {name}" for name in missing))

    def close(self) -> None:
        if self.owns_store:
            self.store.close()


class YahooMarketDataProvider(MarketDataProvider):
    """Research-use yfinance adapter; no real-time/feed guarantees or provider cache."""

    def __init__(self, *, yfinance_module=None):
        if yfinance_module is None:
            try:
                import yfinance as yfinance_module
            except ImportError as exc:
                raise ImportError("Install the Yahoo adapter with pip install -e '.[market_data]'") from exc
        self.yf = yfinance_module

    def historical(self, tickers: tuple[str, ...], *, start: str | None = None,
                   end: str | None = None, interval: str = "1d") -> MarketDataResult:
        parse_tickers(tickers, limit=100)
        if interval not in {"1d", "1wk", "1mo"}:
            raise ValueError("Unsupported interval")
        frames, missing = [], []
        for ticker in tickers:
            kwargs: dict[str, Any] = {"interval": interval, "auto_adjust": False,
                                      "actions": False}
            if start:
                kwargs["start"] = start
            else:
                kwargs["start"] = (datetime.now(UTC) - timedelta(days=365)).date().isoformat()
            if end:
                # Yahoo end is exclusive; users specify an inclusive end date.
                kwargs["end"] = (pd.Timestamp(end) + pd.Timedelta(days=1)).date().isoformat()
            history = self.yf.Ticker(ticker).history(**kwargs)
            if history is None or history.empty:
                missing.append(ticker)
                continue
            frames.append(_frame(ticker, history))
        if not frames:
            raise ValueError("Yahoo returned no historical prices for the requested tickers")
        return MarketDataResult("historical", "yahoo", pd.concat(frames, ignore_index=True),
                                tuple(f"Yahoo returned no prices for {name}" for name in missing))

    def latest(self, tickers: tuple[str, ...]) -> MarketDataResult:
        parse_tickers(tickers, limit=100)
        rows, missing = [], []
        for ticker in tickers:
            # This is the latest available daily BAR, not a real-time market quote.
            history = self.yf.Ticker(ticker).history(
                period="5d", interval="1d", auto_adjust=False, actions=False,
            )
            if history is None or history.empty:
                missing.append(ticker)
                continue
            rows.append(_frame(ticker, history).tail(1))
        if not rows:
            raise ValueError("Yahoo returned no available recent prices")
        return MarketDataResult("latest", "yahoo", pd.concat(rows, ignore_index=True),
                                tuple(f"No latest Yahoo bar for {name}" for name in missing))

    def fundamentals(self, tickers: tuple[str, ...]) -> MarketDataResult:
        parse_tickers(tickers, limit=100)
        rows, missing = [], []
        for ticker in tickers:
            info = self.yf.Ticker(ticker).info or {}
            if not isinstance(info, dict) or not info:
                missing.append(ticker)
                continue
            record = {field: info.get(source) for field, source in FUNDAMENTAL_KEYS.items()}
            rows.append({"ticker": ticker, "as_of": datetime.now(UTC).isoformat(), **record})
        if not rows:
            raise ValueError("Yahoo returned no fundamentals for these symbols")
        return MarketDataResult("fundamentals", "yahoo", pd.DataFrame(rows),
                                tuple(f"No Yahoo fundamentals for {name}" for name in missing))


def cache_market_data(store: DBStore, result: MarketDataResult) -> int:
    """Explicit opt-in snapshot; never write vendor data during ordinary retrieval."""
    count = 0
    if result.action == "fundamentals":
        for record in result.records():
            ticker = record.pop("ticker")
            stamp = record.pop("as_of", None)
            store.upsert_fundamentals(ticker, {**record, "source_provider": result.provider},
                                      as_of=stamp)
            count += 1
    else:
        for ticker, chunk in result.frame.groupby("ticker"):
            index = pd.DatetimeIndex(pd.to_datetime(chunk["timestamp"], utc=True))
            for field in PRICE_FIELDS:
                if field in chunk:
                    numbers = pd.to_numeric(chunk[field], errors="coerce")
                    data = pd.Series(numbers.to_numpy(dtype=float), index=index)
                    store.upsert_series(f"market:{ticker}:{field}", data)
            count += len(chunk)
            store.record_operation(f"market:{ticker}", "market_data_cache", {
                "provider": result.provider, "observations": len(chunk),
                "action": result.action,
            })
    return count
