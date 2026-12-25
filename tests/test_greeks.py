import pytest

from option_pricing.models.binomial import delta_gamma_binomial_crr
from option_pricing.models.bsm import greeks_bsm, price_bsm
from option_pricing.models.greeks import bump_greeks
from option_pricing.models.monte_carlo import price_monte_carlo
from option_pricing.types import MarketData, OptionSpec

MARKET = MarketData(spot=100.0, rate=0.03, dividend_yield=0.01)
SIGMA = 0.20


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_bumped_bsm_greeks_match_closed_form(option_type: str) -> None:
    spec = OptionSpec(100.0, 0.5, option_type)
    exact = greeks_bsm(MARKET, spec, SIGMA)
    bumped = bump_greeks(price_bsm, MARKET, spec, SIGMA)
    for name in ("delta", "gamma", "vega", "theta", "rho"):
        assert getattr(bumped, name) == pytest.approx(getattr(exact, name), rel=5e-3)


@pytest.mark.parametrize("strike", [90.0, 100.0, 110.0])
def test_tree_delta_gamma_match_closed_form(strike: float) -> None:
    spec = OptionSpec(strike, 0.5, "call")
    exact = greeks_bsm(MARKET, spec, SIGMA)
    delta, gamma = delta_gamma_binomial_crr(MARKET, spec, SIGMA)
    assert delta == pytest.approx(exact.delta, abs=2e-3)
    assert gamma == pytest.approx(exact.gamma, rel=1e-2)


def test_monte_carlo_greeks_with_common_random_numbers() -> None:
    spec = OptionSpec(100.0, 0.5, "call")
    exact = greeks_bsm(MARKET, spec, SIGMA)
    bumped = bump_greeks(price_monte_carlo, MARKET, spec, SIGMA)
    assert bumped.delta == pytest.approx(exact.delta, abs=5e-3)
    assert bumped.gamma == pytest.approx(exact.gamma, rel=0.15)
