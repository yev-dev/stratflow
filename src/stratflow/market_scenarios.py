"""Reproducible financial market simulations with labelled synthetic bad ticks.

Scenarios produce both market levels and instrument-appropriate stationary inputs
for the existing univariate anomaly detectors. Labels are injected test fixtures,
not evidence that the implementation can diagnose real market events.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

MarketKind = Literal["fx_spot", "fx_vol", "equity", "equity_vol", "bond"]
MARKET_CASES: tuple[MarketKind, ...] = (
    "fx_spot", "fx_vol", "equity", "equity_vol", "bond"
)


@dataclass(frozen=True)
class MarketScenario:
    kind: MarketKind
    title: str
    description: str
    level: pd.Series
    observations: pd.Series
    transform: str
    units: str
    injected_timestamps: tuple[pd.Timestamp, ...]


def _mean_reverting(
    rng: np.random.Generator, n: int, mean: float, start: float,
    persistence: float, daily_noise: float,
) -> np.ndarray:
    series = np.empty(n, dtype=float)
    series[0] = start
    for i in range(1, n):
        series[i] = (mean + persistence * (series[i - 1] - mean)
                     + rng.normal(0, daily_noise))
    return series


def _bond_price(yields: np.ndarray, coupon: float = 0.03, years: int = 5) -> np.ndarray:
    """Illustrative constant-maturity annual-coupon bond price per 100 par."""
    return np.asarray([
        100 * sum(coupon / (1 + y) ** t for t in range(1, years + 1))
        + 100 / (1 + y) ** years
        for y in yields
    ])


def generate_market_case(
    kind: MarketKind, n: int = 600, seed: int = 42,
) -> MarketScenario:
    """Create a deterministic scenario with three known monitoring-period anomalies.

    FX/equity spot: log returns. FX/equity implied vol: first differences in
    volatility *percentage points*. Bond: price differences in currency points.
    """
    if kind not in MARKET_CASES:
        raise ValueError(f"Unknown market scenario: {kind}")
    if n < 200:
        raise ValueError("Use at least 200 observations")
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n, tz="UTC")
    anomalous_positions = [int(n * fraction) for fraction in (0.84, 0.91, 0.96)]

    if kind == "fx_spot":
        # EUR/USD daily spot levels: 8% annualised volatility, weak drift.
        shocks = rng.normal(0.0, 0.08 / np.sqrt(252), n)
        levels = 1.09 * np.exp(np.cumsum(shocks))
        for i, factor in zip(anomalous_positions, (1.075, 0.93, 1.085)):
            levels[i] *= factor
        title, desc, units = (
            "FX spot — EUR/USD", "Spot quote spikes and reversals (e.g. bad ticks)",
            "USD per EUR",
        )
        transform = "log return: log(P[t] / P[t-1])"
        observations = pd.Series(np.log(levels), index=dates).diff()

    elif kind == "fx_vol":
        # ATM FX implied volatility quoted as decimal, e.g. 0.095 = 9.5%.
        levels = _mean_reverting(rng, n, mean=0.095, start=0.10,
                                 persistence=0.975, daily_noise=0.0012)
        levels = np.clip(levels, 0.04, 0.35)
        for i, jump in zip(anomalous_positions, (0.09, -0.055, 0.12)):
            levels[i] = max(0.01, levels[i] + jump)
        title, desc, units = (
            "FX implied volatility — EUR/USD ATM", "Volatility quote spikes and drops",
            "annualised implied volatility (decimal)",
        )
        transform = "daily difference in volatility percentage points"
        observations = pd.Series(levels, index=dates).diff() * 100.0

    elif kind == "equity":
        # Hypothetical equity with 22% annualised volatility and 6% drift.
        shocks = rng.normal((0.06 - 0.5 * 0.22**2) / 252,
                            0.22 / np.sqrt(252), n)
        levels = 125.0 * np.exp(np.cumsum(shocks))
        for i, factor in zip(anomalous_positions, (1.25, 0.78, 1.19)):
            levels[i] *= factor
        title, desc, units = (
            "Equity spot — hypothetical stock", "Isolated equity price dislocations",
            "currency per share",
        )
        transform = "log return: log(P[t] / P[t-1])"
        observations = pd.Series(np.log(levels), index=dates).diff()

    elif kind == "equity_vol":
        # Equity ATM IV is typically higher and more variable than FX ATM IV.
        levels = _mean_reverting(rng, n, mean=0.24, start=0.22,
                                 persistence=0.97, daily_noise=0.004)
        levels = np.clip(levels, 0.08, 0.65)
        for i, jump in zip(anomalous_positions, (0.22, -0.13, 0.27)):
            levels[i] = max(0.03, levels[i] + jump)
        title, desc, units = (
            "Equity implied volatility — ATM", "Implied volatility surface quote errors",
            "annualised implied volatility (decimal)",
        )
        transform = "daily difference in volatility percentage points"
        observations = pd.Series(levels, index=dates).diff() * 100.0

    else:
        # Constant-maturity, 5-year, fixed-coupon bond; underlying yield in decimals.
        yields = _mean_reverting(rng, n, mean=0.035, start=0.032,
                                 persistence=0.99, daily_noise=0.00045)
        yields = np.clip(yields, 0.001, 0.12)
        levels = _bond_price(yields)
        for i, price_error in zip(anomalous_positions, (4.5, -3.8, 5.0)):
            levels[i] += price_error
        title, desc, units = (
            "Bond price — 5Y fixed coupon", "Bond mispricing relative to smooth yield changes",
            "clean price per 100 face",
        )
        transform = "daily price-point difference: P[t] - P[t-1]"
        observations = pd.Series(levels, index=dates).diff()

    market_levels = pd.Series(levels, index=dates, name=title)
    model_values = observations.iloc[1:].rename("transformed_change")
    if not np.isfinite(model_values).all() or not (market_levels > 0).all():
        raise RuntimeError("Invalid simulated data")
    return MarketScenario(
        kind=kind, title=title, description=desc, level=market_levels,
        observations=model_values, transform=transform, units=units,
        injected_timestamps=tuple(dates[i] for i in anomalous_positions),
    )
