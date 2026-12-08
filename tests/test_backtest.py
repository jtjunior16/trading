"""Engine tests on made-up prices, where every answer can be worked out by hand."""

import numpy as np
import pandas as pd
import pytest

from trading.backtest import resample_signals, run_backtest

DATES = pd.bdate_range("2020-01-01", periods=6)


def frame(data, index=DATES):
    return pd.DataFrame(data, index=index[: len(next(iter(data.values())))], dtype=float)


def signal(date_pos, **w):
    return pd.DataFrame(w, index=[DATES[date_pos]], dtype=float)


def test_buy_and_hold_matches_price_ratio_from_execution_day():
    prices = frame({"A": [100, 110, 121, 133.1, 146.41, 161.051]})
    res = run_backtest(prices, signal(0, A=1.0), cost_bps=0)
    # Signal at close of day 0, bought at close of day 1 (110): day 1 is still flat.
    assert res.equity.iloc[1] == pytest.approx(1.0)
    assert res.equity.iloc[-1] == pytest.approx(161.051 / 110)
    assert res.weights["A"].iloc[-1] == pytest.approx(1.0)


def test_perfect_foresight_signal_gains_nothing():
    """A signal that peeks at tomorrow's move is executed a day late, so it can't profit."""
    prices = frame({"A": [100, 110, 100, 110, 100, 110]})
    peek = (prices["A"].shift(-1) > prices["A"]).astype(float).to_frame("A")
    res = run_backtest(prices, peek, cost_bps=0)
    assert res.equity.iloc[-1] <= 1.0 + 1e-12


def test_costs_are_charged_on_value_traded():
    prices = frame({"A": [100, 100, 100]})
    res = run_backtest(prices, signal(0, A=1.0), cost_bps=10)
    assert res.costs.iloc[1] == pytest.approx(0.001)
    assert res.turnover.iloc[1] == pytest.approx(1.0)
    assert res.equity.iloc[-1] == pytest.approx(0.999)


def test_weights_drift_between_rebalances():
    prices = frame({"A": [100, 100, 200], "B": [100, 100, 100]})
    res = run_backtest(prices, signal(0, A=0.5, B=0.5), cost_bps=0)
    assert res.equity.iloc[-1] == pytest.approx(1.5)
    assert res.weights.iloc[-1]["A"] == pytest.approx(2 / 3)
    assert res.weights.iloc[-1]["B"] == pytest.approx(1 / 3)


def test_rebalance_restores_targets():
    prices = frame({"A": [100, 100, 200, 200], "B": [100, 100, 100, 100]})
    w = pd.DataFrame({"A": [0.5, 0.5], "B": [0.5, 0.5]}, index=DATES[[0, 2]])
    res = run_backtest(prices, w, cost_bps=0)
    assert res.weights.iloc[3]["A"] == pytest.approx(0.5)
    # Moving from 2/3-1/3 back to 1/2-1/2 trades 1/6 of equity out of A and 1/6 into B.
    assert res.turnover.iloc[3] == pytest.approx(1 / 3)


def test_untradable_weight_stays_in_cash():
    prices = frame({"A": [100, 100, 200], "B": [100, 100, 100]})
    tradable = frame({"A": [True, True, True], "B": [False, False, False]}).astype(bool)
    res = run_backtest(prices, signal(0, A=0.5, B=0.5), tradable=tradable, cost_bps=0)
    assert res.weights.iloc[1]["B"] == 0.0
    assert res.weights.iloc[1].sum() == pytest.approx(0.5)  # not scaled up to A=1.0
    assert res.equity.iloc[-1] == pytest.approx(1.5)


def test_cannot_buy_before_first_price():
    prices = frame({"A": [np.nan, np.nan, 100, 110]})
    res = run_backtest(prices, signal(0, A=1.0), cost_bps=0)
    assert res.weights.iloc[1]["A"] == 0.0
    assert res.equity.iloc[-1] == pytest.approx(1.0)  # the one signal couldn't execute


def test_gap_day_carries_last_price():
    prices = frame({"A": [100, 100, np.nan, 120]})
    res = run_backtest(prices, signal(0, A=1.0), cost_bps=0)
    assert res.equity.iloc[2] == pytest.approx(1.0)
    assert res.equity.iloc[3] == pytest.approx(1.2)
    assert res.delistings.empty


def test_delisting_uses_default_return_then_cash():
    prices = frame({"A": [100, 100, 110, np.nan, np.nan, np.nan], "B": [1, 1, 1, 1, 1, 1]})
    res = run_backtest(prices, signal(0, A=1.0), cost_bps=0)
    assert res.equity.iloc[2] == pytest.approx(1.1)
    assert res.equity.iloc[3] == pytest.approx(1.1 * 0.7)  # -30% default
    assert res.weights.iloc[3].sum() == 0.0
    assert res.equity.iloc[-1] == pytest.approx(1.1 * 0.7)
    ev = res.delistings.iloc[0]
    assert (ev["symbol"], ev["date"]) == ("A", DATES[3])


def test_delisting_uses_symbol_specific_return():
    prices = frame({"A": [100, 100, 110, np.nan], "B": [1, 1, 1, 1]})
    cash_merger = run_backtest(prices, signal(0, A=1.0), delist_returns={"A": 0.02}, cost_bps=0)
    worthless = run_backtest(prices, signal(0, A=1.0), delist_returns={"A": -1.0}, cost_bps=0)
    assert cash_merger.equity.iloc[-1] == pytest.approx(1.1 * 1.02)
    assert worthless.equity.iloc[-1] == pytest.approx(0.0)


def test_delist_returns_accepts_a_series():
    prices = frame({"A": [100, 100, 110, np.nan], "B": [1, 1, 1, 1]})
    returns = pd.Series({"A": 0.02})
    result = run_backtest(prices, signal(0, A=1.0), delist_returns=returns, cost_bps=0)
    assert result.equity.iloc[-1] == pytest.approx(1.1 * 1.02)


def test_history_ending_with_the_backtest_is_not_a_delisting():
    prices = frame({"A": [100, 100, 110]})
    res = run_backtest(prices, signal(0, A=1.0), cost_bps=0)
    assert res.delistings.empty
    assert res.equity.iloc[-1] == pytest.approx(1.1)


def test_signal_on_last_day_is_ignored():
    prices = frame({"A": [100, 100, 110]})
    res = run_backtest(prices, signal(2, A=1.0), cost_bps=0)
    assert res.turnover.sum() == 0.0


@pytest.mark.parametrize(
    "w,match",
    [
        ({"A": -0.1}, "long-only"),
        ({"A": 0.7, "B": 0.6}, "more than 1"),
        ({"Z": 1.0}, "no prices"),
    ],
)
def test_invalid_weights_rejected(w, match):
    prices = frame({"A": [100, 100], "B": [100, 100]})
    with pytest.raises(ValueError, match=match):
        run_backtest(prices, signal(0, **w))


def test_resample_signals_keeps_last_trading_day_of_each_month():
    idx = pd.bdate_range("2020-01-27", "2020-03-04")
    w = pd.DataFrame({"A": 1.0}, index=idx)
    kept = resample_signals(w, "ME").index
    assert list(kept) == [pd.Timestamp(d) for d in ("2020-01-31", "2020-02-28", "2020-03-04")]
