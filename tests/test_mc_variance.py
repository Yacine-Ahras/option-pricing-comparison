from option_pricing.models.monte_carlo import price_monte_carlo
from option_pricing.types import MarketData, OptionSpec


def test_control_variate_reduces_std_error() -> None:
    """Verify control variate lowers standard error compared to raw Monte Carlo."""
    market = MarketData(spot=100.0, rate=0.03, dividend_yield=0.01)
    spec = OptionSpec(strike=100.0, maturity=0.5, option_type="call")
    sigma = 0.20
    num_simulations = 20_000

    raw = price_monte_carlo(
        market,
        spec,
        sigma=sigma,
        num_simulations=num_simulations,
        antithetic=False,
        control_variate=False,
        seed=42,
    )
    vr = price_monte_carlo(
        market,
        spec,
        sigma=sigma,
        num_simulations=num_simulations,
        antithetic=True,
        control_variate=True,
        seed=42,
    )

    assert raw.std_error is not None and vr.std_error is not None
    assert vr.std_error < raw.std_error
