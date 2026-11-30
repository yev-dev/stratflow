"""Explicit market-data adapter registry; external vendors register a builder."""

from collections.abc import Callable

from stratflow.config import DatabaseSettings, MarketDataSettings
from stratflow.db.factory import create_db_store

from .base import MarketDataProvider
from .providers import LocalMarketDataProvider, YahooMarketDataProvider

MarketDataBuilder = Callable[[MarketDataSettings, DatabaseSettings], MarketDataProvider]


def _local(_settings: MarketDataSettings, database: DatabaseSettings) -> MarketDataProvider:
    return LocalMarketDataProvider(create_db_store(database), owns_store=True)


def _yahoo(_settings: MarketDataSettings, _database: DatabaseSettings) -> MarketDataProvider:
    return YahooMarketDataProvider()


_PROVIDERS: dict[str, MarketDataBuilder] = {"local": _local, "yahoo": _yahoo}


def register_market_data_provider(name: str, builder: MarketDataBuilder) -> None:
    """Register a trusted backend at application startup; refuse name collisions."""
    if not name or not name.isidentifier() or name in _PROVIDERS:
        raise ValueError("Market data provider name must be new and identifier-like")
    if not callable(builder):
        raise TypeError("Market data provider builder must be callable")
    _PROVIDERS[name] = builder


def available_market_data_providers() -> tuple[str, ...]:
    return tuple(sorted(_PROVIDERS))


def create_market_data_provider(settings: MarketDataSettings,
                                database: DatabaseSettings,
                                *, provider: str | None = None) -> MarketDataProvider:
    name = provider or settings.provider
    try:
        return _PROVIDERS[name](settings, database)
    except KeyError as exc:
        raise ValueError(f"Unknown market data provider {name!r}; "
                         f"available: {', '.join(available_market_data_providers())}") from exc
