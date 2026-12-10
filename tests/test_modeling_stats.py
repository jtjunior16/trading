"""Bootstrap Sharpe intervals and the deflated Sharpe ratio."""

import math

import numpy as np
import pandas as pd
import pytest

from trading.modeling.stats import (
    bootstrap_sharpe,
    deflated_sharpe,
    expected_max_sharpe,
    probabilistic_sharpe,
)


def daily(mean=0.0005, sd=0.01, n=1500, seed=0):
    return pd.Series(np.random.default_rng(seed).normal(mean, sd, n))


def test_bootstrap_interval_contains_the_estimate_and_is_repeatable():
    r = daily()
    a = bootstrap_sharpe(r, samples=500, seed=1)
    b = bootstrap_sharpe(r, samples=500, seed=1)
    assert a == b
    assert a["low"] < a["sharpe"] < a["high"]
    assert a["sharpe"] == pytest.approx(r.mean() / r.std() * math.sqrt(252))
    # Roughly the textbook width: SE of an annual Sharpe ~ sqrt(252 / n).
    width = a["high"] - a["low"]
    assert width == pytest.approx(2 * 1.96 * math.sqrt(252 / len(r)), rel=0.35)


def test_bootstrap_p_value_tracks_the_signal():
    assert bootstrap_sharpe(daily(mean=0.002), samples=300)["p_le_zero"] < 0.01
    assert bootstrap_sharpe(daily(mean=-0.001), samples=300)["p_le_zero"] > 0.9
    with pytest.raises(ValueError, match="need at least"):
        bootstrap_sharpe(daily(n=20))


def test_probabilistic_sharpe_basics():
    assert probabilistic_sharpe(0.0, 0.0, 1000) == pytest.approx(0.5)
    assert probabilistic_sharpe(0.1, 0.0, 1000) > 0.99
    # Negative skew and fat tails lower confidence in the same Sharpe.
    assert probabilistic_sharpe(0.05, 0, 500, skew=-1, kurtosis=8) < probabilistic_sharpe(
        0.05, 0, 500
    )


def test_more_trials_raise_the_hurdle_and_lower_the_dsr():
    r = daily(mean=0.0006)
    assert expected_max_sharpe(1, 0.001) == 0.0
    hurdles = [expected_max_sharpe(n, 0.001) for n in (2, 10, 100)]
    assert hurdles == sorted(hurdles)
    dsrs = [deflated_sharpe(r, n)["dsr"] for n in (1, 10, 100, 1000)]
    assert dsrs == sorted(dsrs, reverse=True)
    one = deflated_sharpe(r, 1)
    assert one["hurdle_annual"] == 0.0 and one["dsr"] > 0.9
