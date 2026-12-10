"""Weekly panel construction."""

import numpy as np
import pandas as pd
import pytest

from trading.modeling.panel import build_panel, week_ends


def test_week_ends_use_the_last_trading_day():
    days = pd.bdate_range("2024-03-25", "2024-04-05")  # two weeks
    days = days.drop(pd.Timestamp("2024-03-29"))  # Good Friday
    assert week_ends(days).tolist() == [pd.Timestamp("2024-03-28"), pd.Timestamp("2024-04-05")]


def test_panel_shapes_and_weekly_values(bars):
    p = bars.panel()
    assert list(p.close.columns) == bars.stocks
    assert list(p.market_close.columns) == bars.market
    assert p.weeks.equals(week_ends(bars.dates))
    wk = p.weeks[3]
    assert p.close.loc[wk, "S03"] == bars.close.loc[wk, "S03"]
    in_week = bars.dates[(bars.dates > p.weeks[2]) & (bars.dates <= wk)]
    expected_dv = (bars.close_raw.loc[in_week, "S03"] * bars.volume.loc[in_week, "S03"]).sum()
    assert p.dollar_volume.loc[wk, "S03"] == pytest.approx(expected_dv)


def test_weekly_close_takes_the_last_close_in_the_week(bars):
    close = bars.close.copy()
    friday = week_ends(bars.dates)[5]
    close.loc[friday, "S02"] = np.nan  # no bar on Friday
    p = build_panel(close, bars.close_raw, bars.volume, bars.periods, bars.stocks, bars.market)
    thursday = bars.dates[bars.dates.get_loc(friday) - 1]
    assert p.close.loc[friday, "S02"] == close.loc[thursday, "S02"]


def test_tradable_follows_membership_on_each_week_end(bars):
    p = bars.panel()
    leave = pd.Timestamp(bars.periods.set_index("symbol").loc["S00", "end_date"])
    join = pd.Timestamp(bars.periods.set_index("symbol").loc["S01", "start_date"])
    assert p.tradable.loc[p.weeks < leave, "S00"].all()
    assert not p.tradable.loc[p.weeks >= leave, "S00"].any()
    assert not p.tradable.loc[p.weeks < join, "S01"].any()
    assert p.tradable.loc[p.weeks >= join, "S01"].all()
    assert p.tradable[bars.stocks[2:]].all().all()


def test_missing_market_symbol_raises(bars):
    with pytest.raises(ValueError, match="market symbols"):
        build_panel(bars.close, bars.close_raw, bars.volume, bars.periods, bars.stocks, ["VIX"])
