"""Deterministic, synthetic offline data for demonstrations and unit tests."""

import numpy as np
import pandas as pd

from stratflow.db.base import DBStore

from .base import MarketDataResult
from .providers import cache_market_data


def seed_market_demo(store: DBStore, *, periods: int = 252, seed: int = 41) -> None:
    """Populate named fictional instruments and a sample index, no vendor access."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=pd.Timestamp.now(tz="UTC").normalize(), periods=periods,
                          freq="B")
    market = rng.normal(0.00025, 0.009, periods)
    specs = (("ALFA", 120.0, 1.2, "Technology", 200e9),
             ("BETA", 80.0, 0.8, "Financial Services", 95e9),
             ("GAMMA", 50.0, 1.45, "Technology", 25e9),
             ("DEMOIDX", 1000.0, 1.0, "Broad Market Index", 600e9))
    for name, level, beta, sector, market_cap in specs:
        noise = rng.normal(0, 0.006, periods) if name != "DEMOIDX" else 0
        close = level * np.exp(np.cumsum(beta * market + noise))
        open_ = close * (1 + rng.normal(0, 0.002, periods))
        high = np.maximum(close, open_) * 1.005
        low = np.minimum(close, open_) * 0.995
        volume = rng.integers(500_000, 2_000_000, periods).astype(float)
        records = pd.DataFrame({"ticker": name, "timestamp": dates, "open": open_,
                                "high": high, "low": low, "close": close,
                                "volume": volume})
        cache_market_data(store, MarketDataResult("historical", "synthetic", records))
        store.upsert_fundamentals(name, {
            "market_cap": market_cap, "sector": sector, "currency": "USD",
            "trailing_pe": 18.5 if name != "DEMOIDX" else None,
            "total_revenue": market_cap * 0.35,
            "short_name": f"Synthetic {name}",
        })
