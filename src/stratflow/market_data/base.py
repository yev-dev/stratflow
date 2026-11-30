"""Backend-neutral market-data contracts; tools never call a vendor directly."""

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

import pandas as pd
import numpy as np


MarketAction = Literal["latest", "historical", "fundamentals"]
MarketChartKind = Literal["none", "auto", "line", "pie"]
_TICKER = re.compile(r"^[A-Z0-9^][A-Z0-9.^=_-]{0,19}$")


def parse_tickers(value: str | list[str] | tuple[str, ...], *, limit: int = 12) -> tuple[str, ...]:
    """Allow Yahoo-style symbols, not arbitrary URLs, expressions or file paths."""
    parts = (re.split(r"[,\s]+", value.strip()) if isinstance(value, str) else list(value))
    tickers = tuple(dict.fromkeys(str(part).strip().upper().removeprefix("$")
                                  for part in parts if str(part).strip()))
    if not tickers or len(tickers) > limit:
        raise ValueError(f"Provide between 1 and {limit} ticker symbols")
    if any(not _TICKER.fullmatch(ticker) for ticker in tickers):
        raise ValueError("Invalid ticker symbol (allowed: A-Z, 0-9, . ^ = _ -)")
    return tickers


def tickers_from_prompt(prompt: str) -> tuple[str, ...]:
    """Accept explicit $AAPL-style tickers or uppercase identifiers in a prompt.

    This deliberately omits ambiguous single-letter words and common instructions.
    Users can always override recognition with the ticker input in CLI/dashboard.
    """
    tagged = re.findall(r"\$(\^?[A-Za-z][\w.=-]{0,19})\b", prompt)
    if tagged:
        return parse_tickers(tagged)
    reserved = {"GET", "SHOW", "DRAW", "LINE", "PLOT", "PIE", "CHART", "FOR", "AND",
                "THE", "WITH", "FROM", "MARKET", "DATA", "PRICE", "PRICES", "HISTORY",
                "HISTORICAL", "LATEST", "FUNDAMENTALS", "USD", "RAG", "LLM", "AS", "OF"}
    candidates = re.findall(r"(?<![\w])([A-Z][A-Z0-9.^=-]{1,14})(?![\w])", prompt)
    return tuple(dict.fromkeys(t for t in candidates if t not in reserved))[:12]


def market_query_from_prompt(prompt: str, *, provider: str = "local",
                             interval: str = "1d") -> "MarketDataQuery | None":
    """Support natural-language market queries while keeping execution arguments explicit."""
    text = prompt.lower()
    triggers = ("market data", "stock price", "share price", "historical price",
                "price history", "latest price", "latest close", "ohlc", "fundamental",
                "market cap", "market capitalisation", "market capitalization",
                "revenue", "pe ratio", "p/e ratio", "dividend", "sector",
                "price chart", "price plot", "line chart", "line plot", "pie chart")
    if not any(item in text for item in triggers):
        return None
    tickers = tickers_from_prompt(prompt)
    if not tickers:
        return None
    if any(item in text for item in ("fundamental", "market cap", "revenue", "p/e",
                                     "dividend", "sector", "pie chart")):
        action = "fundamentals"
    elif any(item in text for item in ("historical", "history", "ohlc", "line chart",
                                       "line plot", "price plot", "price chart")):
        action = "historical"
    else:
        action = "latest"
    return MarketDataQuery(action=action, tickers=tickers, provider=provider,
                           interval=interval)


@dataclass(frozen=True)
class MarketDataQuery:
    action: MarketAction
    tickers: tuple[str, ...]
    provider: str = "local"
    start: str | None = None
    end: str | None = None
    interval: str = "1d"
    chart: MarketChartKind = "auto"
    metric: str = "market_cap"

    def __post_init__(self) -> None:
        if self.action not in {"latest", "historical", "fundamentals"}:
            raise ValueError("Unknown market data action")
        if self.chart not in {"none", "auto", "line", "pie"}:
            raise ValueError("Unknown market data chart style")
        if self.interval not in {"1d", "1wk", "1mo"}:
            raise ValueError("Supported intervals: 1d, 1wk, 1mo")
        if not self.provider.strip():
            raise ValueError("A market data provider is required")
        parse_tickers(self.tickers, limit=100)
        if self.start and self.end and pd.Timestamp(self.start) > pd.Timestamp(self.end):
            raise ValueError("Market history start must be <= end")


@dataclass(frozen=True)
class MarketDataResult:
    action: MarketAction
    provider: str
    frame: pd.DataFrame
    warnings: tuple[str, ...] = ()

    def records(self) -> list[dict[str, Any]]:
        """JSON-safe values for CLI output; NaN is not a JSON number."""
        values = self.frame.copy()
        for column in values.columns:
            if pd.api.types.is_datetime64_any_dtype(values[column]):
                values[column] = values[column].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        rows = values.astype(object).where(pd.notna(values), None).to_dict("records")
        return [{key: value.item() if isinstance(value, np.generic) else value
                 for key, value in row.items()} for row in rows]


@dataclass(frozen=True)
class MarketChart:
    kind: Literal["line", "pie"]
    title: str
    frame: pd.DataFrame = field(repr=False)
    x: str = "timestamp"
    y: str = "close"
    group: str = "ticker"
    caption: str = ""


class MarketDataProvider(ABC):
    """Stable contract for local, Yahoo or future Bloomberg/vendor adapters."""

    @abstractmethod
    def latest(self, tickers: tuple[str, ...]) -> MarketDataResult: ...

    @abstractmethod
    def historical(self, tickers: tuple[str, ...], *, start: str | None = None,
                   end: str | None = None, interval: str = "1d") -> MarketDataResult: ...

    @abstractmethod
    def fundamentals(self, tickers: tuple[str, ...]) -> MarketDataResult: ...

    def close(self) -> None:
        """Optional cleanup hook for network sessions or database connections."""

    def __enter__(self):
        return self

    def __exit__(self, *_args) -> None:
        self.close()
