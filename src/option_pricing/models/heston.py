import math
import time
from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad

from option_pricing.types import MarketData, OptionSpec, PricingResult


@dataclass(frozen=True)
class HestonParams:
    """Parameters for the Heston stochastic volatility model."""

    v0: float     # Initial variance (e.g., 0.04 for 20% vol)
    kappa: float  # Mean-reversion speed of variance
    theta: float  # Long-run variance
    xi: float     # Volatility of variance (vol-of-vol)
    rho: float    # Correlation between spot and variance Brownian motions in (-1, 1)


def average_vol(params: HestonParams, maturity: float) -> float:
    """Square root of the expected average variance over the option's life.

    Used as the BSM volatility in the benchmark, so that both models carry the same
    average variance and the price gap only comes from stochastic volatility.
    """
    kt = params.kappa * maturity
    weight = 1.0 if kt < 1e-12 else (1.0 - math.exp(-kt)) / kt
    return math.sqrt(params.theta + (params.v0 - params.theta) * weight)


def _validate_heston(
    market: MarketData,
    spec: OptionSpec,
    params: HestonParams,
    num_paths: int,
    steps: int,
) -> None:
    """Validate market, option, Heston parameters, and simulation grid inputs."""
    if market.spot <= 0:
        raise ValueError("spot must be strictly positive")
    if spec.strike <= 0:
        raise ValueError("strike must be strictly positive")
    if spec.maturity <= 0:
        raise ValueError("maturity must be strictly positive")
    if spec.option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'")
    if params.v0 < 0 or params.theta < 0 or params.kappa < 0 or params.xi < 0:
        raise ValueError("v0, kappa, theta, and xi must be non-negative")
    if not (-1.0 < params.rho < 1.0):
        raise ValueError("rho must be strictly inside (-1, 1)")
    if num_paths <= 0 or steps <= 0:
        raise ValueError("num_paths and steps must be positive integers")


def _payoff(spot_T: np.ndarray, strike: float, option_type: str) -> np.ndarray:
    """Compute European option payoff vector at maturity."""
    if option_type == "call":
        return np.maximum(spot_T - strike, 0.0)
    return np.maximum(strike - spot_T, 0.0)


def price_heston_mc(
    market: MarketData,
    spec: OptionSpec,
    params: HestonParams,
    num_paths: int = 20_000,
    steps: int = 100,
    antithetic: bool = True,
    seed: int | None = 42,
) -> PricingResult:
    """Price a European option under Heston dynamics using Full Truncation Euler."""
    _validate_heston(market, spec, params, num_paths, steps)
    t0 = time.perf_counter()

    S0: float = market.spot
    r: float = market.rate
    q: float = market.dividend_yield
    K: float = spec.strike
    T: float = spec.maturity

    dt: float = T / steps
    sqrt_dt: float = math.sqrt(dt)
    disc_r: float = math.exp(-r * T)
    rho_ortho: float = math.sqrt(max(0.0, 1.0 - params.rho * params.rho))

    rng = np.random.default_rng(seed)

    if antithetic:
        # Pair (z1, z2) with (-z1, -z2) to lower Monte Carlo variance
        half: int = max(1, num_paths // 2)
        z1_half = rng.standard_normal((half, steps))
        z2_half = rng.standard_normal((half, steps))
        z1 = np.concatenate([z1_half, -z1_half], axis=0)
        z2 = np.concatenate([z2_half, -z2_half], axis=0)
        n_eff: int = half
    else:
        z1 = rng.standard_normal((num_paths, steps))
        z2 = rng.standard_normal((num_paths, steps))
        n_eff = num_paths

    # Correlated Brownian increments: dw_s drives spot, dw_v drives variance
    dw_s = sqrt_dt * z1
    dw_v = sqrt_dt * (params.rho * z1 + rho_ortho * z2)

    log_s = np.full(z1.shape[0], math.log(S0), dtype=np.float64)
    v = np.full(z1.shape[0], params.v0, dtype=np.float64)

    for t in range(steps):
        v_pos = np.maximum(v, 0.0)
        sqrt_v = np.sqrt(v_pos)

        # Full Truncation Euler scheme for log-spot and variance
        log_s = log_s + (r - q - 0.5 * v_pos) * dt + sqrt_v * dw_s[:, t]
        v = (
            v
            + params.kappa * (params.theta - v_pos) * dt
            + params.xi * sqrt_v * dw_v[:, t]
        )

    spot_T = np.exp(log_s)
    discounted_payoffs = disc_r * _payoff(spot_T, K, spec.option_type)

    if antithetic:
        paired = 0.5 * (discounted_payoffs[:half] + discounted_payoffs[half:])
        price: float = float(np.mean(paired))
        std_error: float = (
            float(np.std(paired, ddof=1) / math.sqrt(n_eff)) if n_eff > 1 else 0.0
        )
    else:
        price = float(np.mean(discounted_payoffs))
        std_error = (
            float(np.std(discounted_payoffs, ddof=1) / math.sqrt(n_eff))
            if n_eff > 1
            else 0.0
        )

    elapsed_ms: float = (time.perf_counter() - t0) * 1000.0
    return PricingResult(price=price, std_error=std_error, elapsed_ms=elapsed_ms)


def _characteristic_function(u: complex, maturity: float, params: HestonParams) -> complex:
    """Characteristic function of ln(S_T / F) under Heston, with F the forward price.

    "Little trap" form (Albrecher et al., 2007), stable for long maturities.
    """
    kappa, xi = params.kappa, params.xi
    iu = 1j * u
    b = kappa - params.rho * xi * iu
    d = np.sqrt(b * b + xi * xi * (iu + u * u))
    g = (b - d) / (b + d)
    decay = np.exp(-d * maturity)

    c = (kappa * params.theta / xi**2) * (
        (b - d) * maturity - 2.0 * np.log((1.0 - g * decay) / (1.0 - g))
    )
    d_term = ((b - d) / xi**2) * (1.0 - decay) / (1.0 - g * decay)
    return np.exp(c + d_term * params.v0)


def price_heston_analytic(
    market: MarketData, spec: OptionSpec, params: HestonParams
) -> PricingResult:
    """Price a European option under Heston with the semi-analytic formula.

    Same shape as BSM: call = S e^{-qT} P1 - K e^{-rT} P2, where P1 and P2 are two
    probabilities obtained by numerical integration. It has no Monte Carlo noise and is
    the reference used to check price_heston_mc.
    """
    _validate_heston(market, spec, params, num_paths=1, steps=1)
    if params.xi == 0:
        raise ValueError("xi must be strictly positive for the semi-analytic formula")
    t0 = time.perf_counter()

    S, r, q = market.spot, market.rate, market.dividend_yield
    K, T = spec.strike, spec.maturity
    forward = S * math.exp((r - q) * T)
    log_fk = math.log(forward / K)

    def integrand(u: float, shift: complex) -> float:
        phi = _characteristic_function(u + shift, T, params)
        return float((np.exp(1j * u * log_fk) * phi / (1j * u)).real)

    # P2 = risk-neutral probability of finishing in the money.
    # P1 = same probability when the asset is the numeraire (shift of -i).
    p1 = 0.5 + quad(integrand, 1e-10, np.inf, args=(-1j,), limit=500)[0] / math.pi
    p2 = 0.5 + quad(integrand, 1e-10, np.inf, args=(0j,), limit=500)[0] / math.pi

    disc_spot, disc_strike = S * math.exp(-q * T), K * math.exp(-r * T)
    price = disc_spot * p1 - disc_strike * p2
    if spec.option_type == "put":
        price = price - disc_spot + disc_strike  # put-call parity

    return PricingResult(price=price, elapsed_ms=(time.perf_counter() - t0) * 1000.0)
