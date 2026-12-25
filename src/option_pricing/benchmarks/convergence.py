import pandas as pd

from option_pricing.models.monte_carlo import price_monte_carlo
from option_pricing.types import MarketData, OptionSpec

# label -> (antithetic, control_variate)
VARIANCE_REDUCTION: dict[str, tuple[bool, bool]] = {
    "Plain": (False, False),
    "Antithetic": (True, False),
    "Control variate": (False, True),
    "Both": (True, True),
}


def monte_carlo_convergence(
    market: MarketData,
    spec: OptionSpec,
    sigma: float,
    simulations: list[int],
    seed: int = 42,
) -> pd.DataFrame:
    """Standard error of each Monte Carlo variant (columns) by number of draws (rows)."""
    data = {
        label: [
            price_monte_carlo(market, spec, sigma, n, antithetic, control, seed).std_error
            for n in simulations
        ]
        for label, (antithetic, control) in VARIANCE_REDUCTION.items()
    }
    return pd.DataFrame(data, index=pd.Index(simulations, name="simulations"))
