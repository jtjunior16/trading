import numpy as np
import pandas as pd
import pytest

from trading.backtest import run_backtest
from trading.metrics import annual_volatility, cagr, drawdown, max_drawdown, sharpe, summarize


def series(values):
    return pd.Series(values, index=pd.bdate_range("2020-01-01", periods=len(values)), dtype=float)


def test_max_drawdown():
    eq = series([1.0, 1.2, 0.9, 1.1, 1.3])
    assert max_drawdown(eq) == pytest.approx(0.9 / 1.2 - 1)
    assert drawdown(eq).iloc[-1] == 0.0


def test_cagr_doubling_over_two_years():
    eq = series(np.linspace(1, 2, 2 * 252 + 1))
    assert cagr(eq) == pytest.approx(np.sqrt(2) - 1)


def test_volatility_and_sharpe():
    r = series([0.01, -0.01] * 50)
    assert annual_volatility(r) == pytest.approx(r.std(ddof=1) * np.sqrt(252))
    assert sharpe(r) == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(sharpe(series([0.0] * 10)))


def test_summarize_buy_and_hold():
    prices = pd.DataFrame(
        {"A": np.linspace(100, 200, 253)}, index=pd.bdate_range("2020-01-01", periods=253)
    )
    w = pd.DataFrame({"A": [1.0]}, index=prices.index[:1])
    s = summarize(run_backtest(prices, w, cost_bps=0))
    assert s["total_return"] == pytest.approx(200 / prices["A"].iloc[1] - 1)
    assert s["max_drawdown"] == 0.0
    assert s["annual_turnover"] == pytest.approx(1.0)
    assert 0.99 < s["pct_invested"] <= 1.0
