import math
import time

import numpy as np

from option_pricing.types import MarketData, OptionSpec, PricingResult


def _validate(market: MarketData, spec: OptionSpec, sigma: float, steps: int) -> None:
    """Validate market, option, volatility, and tree depth inputs."""
    if market.spot <= 0:
        raise ValueError("spot must be strictly positive")
    if spec.strike <= 0:
        raise ValueError("strike must be strictly positive")
    if spec.maturity <= 0:
        raise ValueError("maturity must be strictly positive")
    if sigma <= 0:
        raise ValueError("sigma must be strictly positive")
    if steps <= 0:
        raise ValueError("steps must be a positive integer")
    if spec.option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'")


def price_binomial_crr(
    market: MarketData,
    spec: OptionSpec,
    sigma: float,
    steps: int = 200,
    american: bool = False,
) -> PricingResult:
    """Price a European or American option using the Cox-Ross-Rubinstein binomial tree."""
    _validate(market, spec, sigma, steps)
    t0 = time.perf_counter()

    S: float = market.spot
    r: float = market.rate
    q: float = market.dividend_yield
    K: float = spec.strike
    T: float = spec.maturity

    dt: float = T / steps
    u: float = math.exp(sigma * math.sqrt(dt))
    d: float = 1.0 / u
    disc: float = math.exp(-r * dt)

    # Risk-neutral up probability under continuous dividend yield q
    p: float = (math.exp((r - q) * dt) - d) / (u - d)
    if not (0.0 <= p <= 1.0):
        raise ValueError("risk-neutral probability out of [0, 1]; increase steps or check inputs")

    # Terminal spot prices and payoffs at maturity
    j = np.arange(steps + 1, dtype=np.float64)
    spot_T = S * (u ** j) * (d ** (steps - j))

    if spec.option_type == "call":
        values = np.maximum(spot_T - K, 0.0)
    else:
        values = np.maximum(K - spot_T, 0.0)

    # Backward induction from maturity to t = 0
    for step in range(steps - 1, -1, -1):
        values = disc * (p * values[1:] + (1.0 - p) * values[:-1])

        if american:
            # Recompute spot nodes at current time step for early-exercise check
            k_nodes = np.arange(step + 1, dtype=np.float64)
            spot_t = S * (u ** k_nodes) * (d ** (step - k_nodes))
            if spec.option_type == "call":
                exercise = np.maximum(spot_t - K, 0.0)
            else:
                exercise = np.maximum(K - spot_t, 0.0)
            values = np.maximum(values, exercise)

    elapsed_ms: float = (time.perf_counter() - t0) * 1000.0
    return PricingResult(price=float(values[0]), elapsed_ms=elapsed_ms)


def delta_gamma_binomial_crr(
    market: MarketData,
    spec: OptionSpec,
    sigma: float,
    steps: int = 200,
    american: bool = False,
) -> tuple[float, float]:
    """Read delta and gamma directly on the first nodes of the tree.

    Bumping the spot is unreliable on a tree: with a fixed number of steps the price is
    piecewise linear in S, so its second difference is either zero or far too large.
    Instead, we use option values that already sit on the tree grid.
    """
    _validate(market, spec, sigma, steps)
    if steps < 3:
        raise ValueError("steps must be at least 3 to read gamma on the tree")

    dt = spec.maturity / steps
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    S = market.spot

    # An option seen from a node is the same option with a new spot and less time left.
    # Keeping the same dt, and therefore the same u and d, stays on the original tree.
    def node_value(spot: float, steps_done: int) -> float:
        node_market = MarketData(spot, market.rate, market.dividend_yield)
        node_spec = OptionSpec(spec.strike, spec.maturity - steps_done * dt, spec.option_type)
        return price_binomial_crr(
            node_market, node_spec, sigma, steps - steps_done, american
        ).price

    # Delta: slope between the two nodes at step 1
    delta = (node_value(S * u, 1) - node_value(S * d, 1)) / (S * u - S * d)

    # Gamma: change in slope between the three nodes at step 2
    s_up, s_mid, s_dn = S * u * u, S, S * d * d
    v_up, v_mid, v_dn = node_value(s_up, 2), node_value(s_mid, 2), node_value(s_dn, 2)
    slope_up = (v_up - v_mid) / (s_up - s_mid)
    slope_dn = (v_mid - v_dn) / (s_mid - s_dn)
    gamma = (slope_up - slope_dn) / (0.5 * (s_up - s_dn))
    return delta, gamma
