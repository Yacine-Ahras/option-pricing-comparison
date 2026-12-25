import math

from option_pricing.models.binomial import price_binomial_crr
from option_pricing.models.bsm import price_bsm
from option_pricing.models.monte_carlo import price_monte_carlo
from option_pricing.types import MarketData, OptionSpec


def test_bsm_put_call_parity() -> None:
    """Verify put-call parity under continuous dividend yield."""
    market = MarketData(spot=100.0, rate=0.04, dividend_yield=0.01)
    call_spec = OptionSpec(strike=105.0, maturity=0.75, option_type="call")
    put_spec = OptionSpec(strike=105.0, maturity=0.75, option_type="put")
    sigma = 0.22

    call_price = price_bsm(market, call_spec, sigma).price
    put_price = price_bsm(market, put_spec, sigma).price

    lhs = call_price - put_price
    rhs = market.spot * math.exp(-market.dividend_yield * call_spec.maturity) - (
        call_spec.strike * math.exp(-market.rate * call_spec.maturity)
    )
    assert math.isclose(lhs, rhs, rel_tol=1e-6, abs_tol=1e-6)


def test_binomial_converges_to_bsm() -> None:
    """Verify CRR tree stays close to BSM with 400 steps."""
    market = MarketData(spot=100.0, rate=0.03, dividend_yield=0.0)
    spec = OptionSpec(strike=100.0, maturity=1.0, option_type="call")
    sigma = 0.20

    bsm_price = price_bsm(market, spec, sigma).price
    binom_price = price_binomial_crr(market, spec, sigma, steps=400).price
    assert abs(binom_price - bsm_price) < 0.05


def test_monte_carlo_reproducible_seed() -> None:
    """Verify fixed seed gives identical Monte Carlo estimates."""
    market = MarketData(spot=100.0, rate=0.03, dividend_yield=0.01)
    spec = OptionSpec(strike=100.0, maturity=0.5, option_type="put")

    res_a = price_monte_carlo(market, spec, sigma=0.2, num_simulations=5_000, seed=123)
    res_b = price_monte_carlo(market, spec, sigma=0.2, num_simulations=5_000, seed=123)
    assert res_a.price == res_b.price


def test_american_put_is_worth_more_than_european() -> None:
    """Early exercise has value for a put when rates are positive."""
    market = MarketData(spot=100.0, rate=0.05)
    spec = OptionSpec(strike=110.0, maturity=1.0, option_type="put")
    european = price_binomial_crr(market, spec, 0.2).price
    american = price_binomial_crr(market, spec, 0.2, american=True).price
    assert american > european + 0.1


def test_american_call_without_dividend_equals_european() -> None:
    """Without dividends, exercising a call early is never optimal."""
    market = MarketData(spot=100.0, rate=0.05)
    spec = OptionSpec(strike=100.0, maturity=1.0, option_type="call")
    european = price_binomial_crr(market, spec, 0.2).price
    american = price_binomial_crr(market, spec, 0.2, american=True).price
    assert math.isclose(american, european, rel_tol=1e-9)


def test_monte_carlo_agrees_with_bsm() -> None:
    """The exact price must lie within four standard errors."""
    market = MarketData(spot=100.0, rate=0.03, dividend_yield=0.01)
    spec = OptionSpec(strike=105.0, maturity=0.5, option_type="put")
    result = price_monte_carlo(market, spec, 0.2)
    assert abs(result.price - price_bsm(market, spec, 0.2).price) < 4 * result.std_error
