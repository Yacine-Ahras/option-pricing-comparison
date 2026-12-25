import pytest

from option_pricing.models.bsm import implied_vol_bsm, price_bsm
from option_pricing.types import MarketData, OptionSpec

MARKET = MarketData(spot=100.0, rate=0.03, dividend_yield=0.01)


@pytest.mark.parametrize("strike", [85.0, 100.0, 115.0])
@pytest.mark.parametrize("option_type", ["call", "put"])
def test_implied_vol_recovers_input(strike: float, option_type: str) -> None:
    spec = OptionSpec(strike, 0.5, option_type)
    price = price_bsm(MARKET, spec, 0.23).price
    assert implied_vol_bsm(MARKET, spec, price) == pytest.approx(0.23, abs=1e-6)


@pytest.mark.parametrize("price", [-1.0, 0.0, 150.0])
def test_implied_vol_rejects_impossible_price(price: float) -> None:
    with pytest.raises(ValueError):
        implied_vol_bsm(MARKET, OptionSpec(100.0, 0.5), price)
