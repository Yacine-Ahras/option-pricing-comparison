"""Optional study: how the bump size changes the accuracy of gamma.

Self-contained: nothing else in the package depends on this file.
"""

import numpy as np
import pandas as pd

from option_pricing.models.binomial import price_binomial_crr
from option_pricing.models.bsm import greeks_bsm, price_bsm
from option_pricing.models.greeks import BumpConfig, bump_greeks
from option_pricing.models.monte_carlo import price_monte_carlo
from option_pricing.types import MarketData, OptionSpec


def gamma_error_by_bump(
    market: MarketData,
    spec: OptionSpec,
    sigma: float,
    spot_bumps: list[float],
    num_seeds: int = 30,
) -> pd.DataFrame:
    """Relative error of bumped gamma against the closed formula, for each bump size.

    Monte Carlo errors are root mean squared errors over several seeds, because a single
    run could look accurate by luck.
    """
    exact = greeks_bsm(market, spec, sigma).gamma

    def mc_price(spot: float, seed: int) -> float:
        bumped = MarketData(spot, market.rate, market.dividend_yield)
        return price_monte_carlo(bumped, spec, sigma, seed=seed).price

    def mc_gamma(h: float, seeds: tuple[int, int, int]) -> float:
        up = mc_price(market.spot + h, seeds[0])
        mid = mc_price(market.spot, seeds[1])
        down = mc_price(market.spot - h, seeds[2])
        return (up - 2.0 * mid + down) / h**2

    def rmse(gammas: list[float]) -> float:
        return float(np.sqrt(np.mean((np.array(gammas) - exact) ** 2)))

    rows = []
    for bump in spot_bumps:
        h = bump * market.spot
        config = BumpConfig(spot_rel=bump)
        gamma_bsm = bump_greeks(price_bsm, market, spec, sigma, config).gamma
        gamma_tree = bump_greeks(price_binomial_crr, market, spec, sigma, config).gamma
        same_draws = [mc_gamma(h, (i, i, i)) for i in range(num_seeds)]
        new_draws = [mc_gamma(h, (3 * i, 3 * i + 1, 3 * i + 2)) for i in range(num_seeds)]
        rows.append(
            {
                "bump": bump,
                "BSM": abs(gamma_bsm - exact) / exact,
                "Binomial tree": abs(gamma_tree - exact) / exact,
                "MC, same draws": rmse(same_draws) / exact,
                "MC, independent draws": rmse(new_draws) / exact,
            }
        )
    return pd.DataFrame(rows).set_index("bump")
