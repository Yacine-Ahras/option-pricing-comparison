from dataclasses import dataclass

import pandas as pd

from option_pricing.models.binomial import price_binomial_crr
from option_pricing.models.bsm import price_bsm
from option_pricing.models.heston import (
    HestonParams,
    average_vol,
    price_heston_analytic,
    price_heston_mc,
)
from option_pricing.models.monte_carlo import price_monte_carlo
from option_pricing.types import MarketData, OptionSpec, PricingResult


@dataclass(frozen=True)
class MarketRegime:
    """Market environment used to benchmark the pricing models."""

    name: str
    market: MarketData
    heston: HestonParams


# Illustrative parameters, not calibrated to market quotes.
DEFAULT_REGIMES: dict[str, MarketRegime] = {
    "low_vol": MarketRegime(
        name="low_vol",
        market=MarketData(spot=100.0, rate=0.03, dividend_yield=0.01),
        heston=HestonParams(v0=0.0144, kappa=2.0, theta=0.0144, xi=0.25, rho=-0.5),
    ),
    "normal": MarketRegime(
        name="normal",
        market=MarketData(spot=100.0, rate=0.03, dividend_yield=0.01),
        heston=HestonParams(v0=0.04, kappa=1.8, theta=0.04, xi=0.40, rho=-0.7),
    ),
    "stress_skew": MarketRegime(
        name="stress_skew",
        market=MarketData(spot=100.0, rate=0.02, dividend_yield=0.01),
        heston=HestonParams(v0=0.1444, kappa=1.5, theta=0.09, xi=0.75, rho=-0.85),
    ),
}


def benchmark_regime(
    regime: MarketRegime,
    spec: OptionSpec,
    binomial_steps: int = 200,
    mc_simulations: int = 50_000,
    heston_paths: int = 20_000,
    heston_steps: int = 100,
    seed: int = 42,
) -> pd.DataFrame:
    """Compare each numerical method with the exact price of its own model.

    Tree and Monte Carlo are compared with BSM, Heston Monte Carlo with semi-analytic
    Heston. The gap between BSM and Heston is a model difference, not a numerical error.
    """
    market, heston = regime.market, regime.heston
    sigma = average_vol(heston, spec.maturity)

    bsm = price_bsm(market, spec, sigma)
    tree = price_binomial_crr(market, spec, sigma, steps=binomial_steps)
    mc_plain = price_monte_carlo(
        market, spec, sigma, mc_simulations, antithetic=False, control_variate=False, seed=seed
    )
    mc_reduced = price_monte_carlo(market, spec, sigma, mc_simulations, seed=seed)
    heston_ref = price_heston_analytic(market, spec, heston)
    heston_mc = price_heston_mc(market, spec, heston, heston_paths, heston_steps, seed=seed)

    # (method, result, reference price of the same model)
    results: list[tuple[str, PricingResult, float]] = [
        ("BSM closed form", bsm, bsm.price),
        ("Binomial CRR", tree, bsm.price),
        ("MC plain", mc_plain, bsm.price),
        ("MC variance reduction", mc_reduced, bsm.price),
        ("Heston semi-analytic", heston_ref, heston_ref.price),
        ("Heston MC", heston_mc, heston_ref.price),
    ]
    return pd.DataFrame(
        [
            {
                "regime": regime.name,
                "bsm_vol": sigma,
                "method": method,
                "price": result.price,
                "error": result.price - reference,
                "std_error": result.std_error,
                "elapsed_ms": result.elapsed_ms,
            }
            for method, result, reference in results
        ]
    )


def run_benchmark_suite(
    spec: OptionSpec,
    regimes: dict[str, MarketRegime] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Run the model comparison across all configured market regimes."""
    active_regimes = regimes if regimes is not None else DEFAULT_REGIMES
    frames = [benchmark_regime(regime, spec, seed=seed) for regime in active_regimes.values()]
    return pd.concat(frames, ignore_index=True)
