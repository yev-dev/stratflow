import numpy as np
import pandas as pd
import pytest

from stratflow.market_scenarios import MARKET_CASES, generate_market_case


@pytest.fixture
def segments():
    rng = np.random.default_rng(99)
    values = rng.normal(0, 0.005, 400)
    values[375] += 0.07
    index = pd.bdate_range("2022-01-03", periods=len(values), tz="UTC")
    full = pd.Series(values, index=index)
    return full.iloc[:240], full.iloc[240:320], full.iloc[320:]


@pytest.fixture
def fx_prices():
    return generate_market_case("fx_spot", n=500, seed=101)


@pytest.fixture
def fx_vol_prices():
    return generate_market_case("fx_vol", n=500, seed=102)


@pytest.fixture
def equity_prices():
    return generate_market_case("equity", n=500, seed=103)


@pytest.fixture
def equity_vol_prices():
    return generate_market_case("equity_vol", n=500, seed=104)


@pytest.fixture
def bond_prices():
    return generate_market_case("bond", n=500, seed=105)


@pytest.fixture(params=MARKET_CASES, ids=MARKET_CASES)
def market_case(request):
    """Parametrise cross-detector regression tests over all five instruments."""
    return generate_market_case(request.param, n=500, seed=2026)

