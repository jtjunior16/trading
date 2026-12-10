"""Forward-return targets, aligned with the engine's execution."""

import numpy as np
import pandas as pd
import pytest

from trading.backtest import run_backtest
from trading.modeling.panel import build_panel
from trading.modeling.targets import forward_returns


def test_target_runs_from_the_day_after_the_signal(bars):
    p = bars.panel()
    fwd, ends = forward_returns(p, horizon=4)
    t = 10
    entry = bars.dates[bars.dates.get_loc(p.weeks[t]) + 1]
    exit_ = bars.dates[bars.dates.get_loc(p.weeks[t + 4]) + 1]
    expected = bars.close.loc[exit_, "S03"] / bars.close.loc[entry, "S03"] - 1
    assert fwd.iloc[t]["S03"] == pytest.approx(expected)
    assert ends.iloc[t] == exit_
    assert fwd.iloc[-4:].isna().all().all() and ends.iloc[-4:].isna().all()


def test_target_matches_the_engine(bars):
    """Holding one stock from a weekly signal for 4 weeks earns exactly the target."""
    p = bars.panel()
    fwd, _ = forward_returns(p, horizon=4)
    t = 15
    w = pd.DataFrame({"S04": [1.0, 0.0]}, index=[p.weeks[t], p.weeks[t + 4]])
    res = run_backtest(bars.close[bars.stocks], w, cost_bps=0)
    exit_day = bars.dates[bars.dates.get_loc(p.weeks[t + 4]) + 1]
    assert res.equity[exit_day] - 1 == pytest.approx(fwd.iloc[t]["S04"])


def test_delisting_inside_the_window_uses_the_delist_return(bars):
    close = bars.close.copy()
    p0 = bars.panel()
    t = 20
    last_day = bars.dates[bars.dates.get_loc(p0.weeks[t]) + 3]
    close.loc[close.index > last_day, "S05"] = np.nan
    p = build_panel(close, bars.close_raw, bars.volume, bars.periods, bars.stocks, bars.market)
    entry = bars.dates[bars.dates.get_loc(p.weeks[t]) + 1]
    base = close.loc[last_day, "S05"] / close.loc[entry, "S05"]
    fwd, _ = forward_returns(p, 4, delist_returns={"S05": 0.10})
    assert fwd.iloc[t]["S05"] == pytest.approx(base * 1.10 - 1)
    fwd_default, _ = forward_returns(p, 4)
    assert fwd_default.iloc[t]["S05"] == pytest.approx(base * 0.70 - 1)
    assert fwd.iloc[t + 2 :]["S05"].isna().all()  # can't buy after the history ends


def test_gap_at_exit_carries_the_last_price(bars):
    close = bars.close.copy()
    p0 = bars.panel()
    t = 12
    exit_day = bars.dates[bars.dates.get_loc(p0.weeks[t + 4]) + 1]
    close.loc[exit_day, "S06"] = np.nan
    p = build_panel(close, bars.close_raw, bars.volume, bars.periods, bars.stocks, bars.market)
    entry = bars.dates[bars.dates.get_loc(p.weeks[t]) + 1]
    prev = bars.dates[bars.dates.get_loc(exit_day) - 1]
    fwd, _ = forward_returns(p, 4)
    assert fwd.iloc[t]["S06"] == pytest.approx(close.loc[prev, "S06"] / close.loc[entry, "S06"] - 1)


def test_bad_horizon_raises(bars):
    with pytest.raises(ValueError, match="horizon"):
        forward_returns(bars.panel(), horizon=0)
