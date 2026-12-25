"""Tests for the optional gamma study (delete together with gamma_study.py)."""

from option_pricing.benchmarks.gamma_study import gamma_error_by_bump
from option_pricing.types import MarketData, OptionSpec


def test_common_draws_beat_independent_draws_and_tree_bump_fails() -> None:
    market = MarketData(spot=100.0, rate=0.03, dividend_yield=0.01)
    errors = gamma_error_by_bump(market, OptionSpec(100.0, 0.5), 0.2, [0.01], num_seeds=10)
    row = errors.loc[0.01]
    assert row["MC, same draws"] < row["MC, independent draws"] / 5
    assert row["Binomial tree"] > 0.5
