import math
import time

import numpy as np

from option_pricing.types import MarketData, OptionSpec, PricingResult


def _validate(
    market: MarketData,
    spec: OptionSpec,
    sigma: float,
    num_simulations: int,
) -> None:
    """Validate market, option, volatility, and simulation count inputs."""
    if market.spot <= 0:
        raise ValueError("spot must be strictly positive")
    if spec.strike <= 0:
        raise ValueError("strike must be strictly positive")
    if spec.maturity <= 0:
        raise ValueError("maturity must be strictly positive")
    if sigma <= 0:
        raise ValueError("sigma must be strictly positive")
    if num_simulations <= 0:
        raise ValueError("num_simulations must be a positive integer")
    if spec.option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'")


def _payoff(spot_T: np.ndarray, strike: float, option_type: str) -> np.ndarray:
    """Compute European option payoff vector at maturity."""
    if option_type == "call":
        return np.maximum(spot_T - strike, 0.0)
    return np.maximum(strike - spot_T, 0.0)


def price_monte_carlo(
    market: MarketData,
    spec: OptionSpec,
    sigma: float,
    num_simulations: int = 50_000,
    antithetic: bool = True,
    control_variate: bool = True,
    seed: int | None = 42,
) -> PricingResult:
    """Price a European option via GBM Monte Carlo with optional variance reduction."""
    _validate(market, spec, sigma, num_simulations)
    t0 = time.perf_counter()

    S: float = market.spot
    r: float = market.rate
    q: float = market.dividend_yield
    K: float = spec.strike
    T: float = spec.maturity

    rng = np.random.default_rng(seed)
    drift: float = (r - q - 0.5 * sigma * sigma) * T
    vol_sqrt_t: float = sigma * math.sqrt(T)
    disc_r: float = math.exp(-r * T)
    disc_q: float = math.exp(-q * T)

    if antithetic:
        # Use paired draws (Z, -Z) so the total sample size stays close to num_simulations
        half: int = max(1, num_simulations // 2)
        z_half = rng.standard_normal(half)
        z = np.concatenate([z_half, -z_half])
        spot_T = S * np.exp(drift + vol_sqrt_t * z)
        raw_payoffs = _payoff(spot_T, K, spec.option_type)
        # Average each antithetic pair to form lower-variance independent samples
        samples = disc_r * 0.5 * (raw_payoffs[:half] + raw_payoffs[half:])
        disc_spot_samples = disc_r * 0.5 * (spot_T[:half] + spot_T[half:])
        n_eff: int = half
    else:
        z = rng.standard_normal(num_simulations)
        spot_T = S * np.exp(drift + vol_sqrt_t * z)
        samples = disc_r * _payoff(spot_T, K, spec.option_type)
        disc_spot_samples = disc_r * spot_T
        n_eff = num_simulations

    expected_disc_spot: float = S * disc_q

    if control_variate and n_eff > 1:
        # Estimate optimal regression coefficient beta = Cov(Y, X) / Var(X)
        cov_matrix = np.cov(samples, disc_spot_samples, ddof=1)
        var_x: float = float(cov_matrix[1, 1])
        if var_x > 0.0:
            beta: float = float(cov_matrix[0, 1]) / var_x
            samples = samples - beta * (disc_spot_samples - expected_disc_spot)

    price: float = float(np.mean(samples))
    std_error: float = float(np.std(samples, ddof=1) / math.sqrt(n_eff)) if n_eff > 1 else 0.0
    elapsed_ms: float = (time.perf_counter() - t0) * 1000.0

    return PricingResult(price=price, std_error=std_error, elapsed_ms=elapsed_ms)
