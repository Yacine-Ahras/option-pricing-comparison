from collections.abc import Callable
from dataclasses import dataclass

from option_pricing.models.bsm import Greeks
from option_pricing.types import MarketData, OptionSpec, PricingResult

PricerFn = Callable[[MarketData, OptionSpec, float], PricingResult]


@dataclass(frozen=True)
class BumpConfig:
    """Finite-difference bump sizes for numerical Greeks estimation."""

    spot_rel: float = 1e-2      # Relative bump on spot price (e.g. 1% for MC stability)
    vol_abs: float = 1e-2       # Absolute bump on volatility (e.g. 1 vol point)
    time_abs: float = 1.0 / 365 # Time step in years for theta
    rate_abs: float = 1e-4      # Absolute rate bump for rho


def bump_greeks(
    pricer: PricerFn,
    market: MarketData,
    spec: OptionSpec,
    sigma: float,
    config: BumpConfig | None = None,
) -> Greeks:
    """Estimate Greeks by repricing the option after small changes in the inputs.

    Central differences are used everywhere except for theta (one-day backward step).

    - Monte Carlo: the pricer must use the same seed at every call, so that the random
      noise cancels out between prices (common random numbers).
    - Binomial tree: do not use this gamma, see delta_gamma_binomial_crr instead.
    """
    cfg = config if config is not None else BumpConfig()

    base = pricer(market, spec, sigma).price
    h_s = market.spot * cfg.spot_rel
    h_v = cfg.vol_abs
    h_r = cfg.rate_abs

    # Spot bumps for Delta and Gamma
    mkt_up = MarketData(market.spot + h_s, market.rate, market.dividend_yield)
    mkt_dn = MarketData(market.spot - h_s, market.rate, market.dividend_yield)
    p_up = pricer(mkt_up, spec, sigma).price
    p_dn = pricer(mkt_dn, spec, sigma).price

    delta = (p_up - p_dn) / (2.0 * h_s)
    gamma = (p_up - 2.0 * base + p_dn) / (h_s * h_s)

    # Volatility bump for Vega (per 1.0 vol unit, matching BSM convention)
    v_up = sigma + h_v
    v_dn = max(1e-6, sigma - h_v)
    vega = (pricer(market, spec, v_up).price - pricer(market, spec, v_dn).price) / (v_up - v_dn)

    # Maturity bump for Theta (negative when option value decays as T shrinks)
    h_t = min(cfg.time_abs, spec.maturity * 0.25)
    spec_t_dn = OptionSpec(spec.strike, spec.maturity - h_t, spec.option_type)
    p_t_dn = pricer(market, spec_t_dn, sigma).price
    theta = (p_t_dn - base) / h_t

    # Rate bump for Rho
    mkt_r_up = MarketData(market.spot, market.rate + h_r, market.dividend_yield)
    mkt_r_dn = MarketData(market.spot, market.rate - h_r, market.dividend_yield)
    rho = (pricer(mkt_r_up, spec, sigma).price - pricer(mkt_r_dn, spec, sigma).price) / (2.0 * h_r)

    return Greeks(delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho)
