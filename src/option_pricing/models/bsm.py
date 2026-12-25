import math
import time
from dataclasses import dataclass

from scipy.stats import norm

from option_pricing.types import MarketData, OptionSpec, PricingResult


@dataclass(frozen=True)
class Greeks:
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float


def _validate(market: MarketData, spec: OptionSpec, sigma: float) -> None:
    if market.spot <= 0:
        raise ValueError("spot must be strictly positive")
    if spec.strike <= 0:
        raise ValueError("strike must be strictly positive")
    if spec.maturity <= 0:
        raise ValueError("maturity must be strictly positive")
    if sigma <= 0:
        raise ValueError("sigma must be strictly positive")


def _d1_d2(market: MarketData, spec: OptionSpec, sigma: float) -> tuple[float, float]:
    S, r, q = market.spot, market.rate, market.dividend_yield
    K, T = spec.strike, spec.maturity
    vol_sqrt_t = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return d1, d2


def price_bsm(market: MarketData, spec: OptionSpec, sigma: float) -> PricingResult:
    """Price a European option with the Black-Scholes-Merton closed formula."""
    _validate(market, spec, sigma)
    t0 = time.perf_counter()

    S, r, q = market.spot, market.rate, market.dividend_yield
    K, T = spec.strike, spec.maturity
    d1, d2 = _d1_d2(market, spec, sigma)

    disc_q = math.exp(-q * T)
    disc_r = math.exp(-r * T)

    if spec.option_type == "call":
        price = S * disc_q * norm.cdf(d1) - K * disc_r * norm.cdf(d2)
    elif spec.option_type == "put":
        price = K * disc_r * norm.cdf(-d2) - S * disc_q * norm.cdf(-d1)
    else:
        raise ValueError("option_type must be 'call' or 'put'")

    return PricingResult(price=float(price), elapsed_ms=(time.perf_counter() - t0) * 1000.0)


def greeks_bsm(market: MarketData, spec: OptionSpec, sigma: float) -> Greeks:
    """Closed-form Greeks. Vega and rho are per 1.00 move, theta is per year."""
    _validate(market, spec, sigma)
    S, r, q = market.spot, market.rate, market.dividend_yield
    K, T = spec.strike, spec.maturity
    sqrt_t = math.sqrt(T)
    d1, d2 = _d1_d2(market, spec, sigma)

    disc_q = math.exp(-q * T)
    disc_r = math.exp(-r * T)
    pdf_d1 = norm.pdf(d1)

    gamma = (disc_q * pdf_d1) / (S * sigma * sqrt_t)
    vega = S * disc_q * pdf_d1 * sqrt_t  # per 1.00 of vol (divide by 100 for one vol point)

    if spec.option_type == "call":
        delta = disc_q * norm.cdf(d1)
        theta = (
            -(S * disc_q * pdf_d1 * sigma) / (2.0 * sqrt_t)
            - r * K * disc_r * norm.cdf(d2)
            + q * S * disc_q * norm.cdf(d1)
        )
        rho = K * T * disc_r * norm.cdf(d2)
    elif spec.option_type == "put":
        delta = disc_q * (norm.cdf(d1) - 1.0)
        theta = (
            -(S * disc_q * pdf_d1 * sigma) / (2.0 * sqrt_t)
            + r * K * disc_r * norm.cdf(-d2)
            - q * S * disc_q * norm.cdf(-d1)
        )
        rho = -K * T * disc_r * norm.cdf(-d2)
    else:
        raise ValueError("option_type must be 'call' or 'put'")

    return Greeks(
        delta=float(delta), gamma=float(gamma), vega=float(vega), theta=float(theta), rho=float(rho)
    )


def implied_vol_bsm(
    market: MarketData,
    spec: OptionSpec,
    target_price: float,
    tol: float = 1e-8,
    max_iter: int = 100,
) -> float:
    """Find the volatility that makes the BSM price equal to target_price (bisection).

    Bisection works because the BSM price is strictly increasing in volatility (vega > 0).
    """
    low, high = 1e-4, 5.0
    price_low = price_bsm(market, spec, low).price
    price_high = price_bsm(market, spec, high).price
    if not (price_low <= target_price <= price_high):
        raise ValueError("target_price is outside the range reachable by BSM: no implied volatility")

    for _ in range(max_iter):
        mid = 0.5 * (low + high)
        if price_bsm(market, spec, mid).price < target_price:
            low = mid
        else:
            high = mid
        if high - low < tol:
            break
    return 0.5 * (low + high)
