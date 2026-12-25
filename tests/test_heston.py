import math

import pytest

from option_pricing.benchmarks.compare import DEFAULT_REGIMES
from option_pricing.models.bsm import price_bsm
from option_pricing.models.heston import HestonParams, price_heston_analytic, price_heston_mc
from option_pricing.types import MarketData, OptionSpec
from option_pricing.volatility.iv_surface import build_heston_iv_surface

MARKET = MarketData(spot=100.0, rate=0.03, dividend_yield=0.01)


def test_heston_tends_to_bsm_when_variance_is_constant() -> None:
    """With almost no vol-of-vol and v0 = theta, Heston becomes BSM."""
    params = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.001, rho=-0.5)
    spec = OptionSpec(105.0, 1.0, "call")
    heston = price_heston_analytic(MARKET, spec, params).price
    assert heston == pytest.approx(price_bsm(MARKET, spec, 0.20).price, abs=1e-3)


def test_heston_published_reference_price() -> None:
    """Test case with reference price 5.785155450 (Fang and Oosterlee, 2008)."""
    params = HestonParams(v0=0.0175, kappa=1.5768, theta=0.0398, xi=0.5751, rho=-0.5711)
    spec = OptionSpec(100.0, 1.0, "call")
    price = price_heston_analytic(MarketData(100.0, 0.0), spec, params).price
    assert price == pytest.approx(5.785155450, abs=1e-6)


@pytest.mark.parametrize("name", list(DEFAULT_REGIMES))
def test_heston_mc_agrees_with_semi_analytic(name: str) -> None:
    regime = DEFAULT_REGIMES[name]
    spec = OptionSpec(100.0, 0.5, "call")
    reference = price_heston_analytic(regime.market, spec, regime.heston).price
    result = price_heston_mc(regime.market, spec, regime.heston)
    assert abs(result.price - reference) < 4 * result.std_error


def test_heston_put_call_parity_in_mc() -> None:
    """Parity is not imposed in the simulation, so this checks the drift."""
    params = DEFAULT_REGIMES["normal"].heston
    call = price_heston_mc(MARKET, OptionSpec(100.0, 0.5, "call"), params)
    put = price_heston_mc(MARKET, OptionSpec(100.0, 0.5, "put"), params)
    parity = 100.0 * math.exp(-0.005) - 100.0 * math.exp(-0.015)
    assert abs(call.price - put.price - parity) < 4 * (call.std_error + put.std_error)


def test_negative_correlation_creates_downward_skew() -> None:
    params = DEFAULT_REGIMES["normal"].heston
    surface = build_heston_iv_surface(MARKET, params, [90.0, 100.0, 110.0], [0.5])
    low, mid, high = surface.iloc[0]
    assert low > mid > high
