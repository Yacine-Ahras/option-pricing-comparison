from dataclasses import dataclass
from typing import Literal

OptionType = Literal["call", "put"]


@dataclass(frozen=True)
class MarketData:
    spot: float          # S
    rate: float          # r (continuously compounded risk-free rate)
    dividend_yield: float = 0.0  # q (continuous yield)


@dataclass(frozen=True)
class OptionSpec:
    strike: float        # K
    maturity: float      # T (in years)
    option_type: OptionType = "call"


@dataclass(frozen=True)
class PricingResult:
    price: float
    std_error: float | None = None
    elapsed_ms: float | None = None
