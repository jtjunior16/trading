"""Shared fixtures."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

MARKET = ["SPY", "TLT", "GLD", "IEF", "SHY"]


class Bars:
    """Synthetic daily bars: adjusted close, raw close, raw volume, membership periods."""

    def __init__(self, n_days: int = 600, n_stocks: int = 8, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.dates = pd.bdate_range("2016-01-04", periods=n_days, name="date")
        self.stocks = [f"S{i:02d}" for i in range(n_stocks)]
        cols = self.stocks + MARKET
        rets = rng.normal(0.0004, 0.015, size=(n_days, len(cols)))
        self.close = pd.DataFrame(100 * np.exp(np.cumsum(rets, axis=0)), self.dates, cols)
        self.close_raw = self.close * 1.1
        self.volume = pd.DataFrame(
            rng.integers(1e5, 1e6, size=(n_days, len(cols))).astype(float), self.dates, cols
        )
        # S00 leaves the index a third of the way in; S01 joins halfway; the rest stay.
        third, half = self.dates[n_days // 3].date(), self.dates[n_days // 2].date()
        rows = [("S00", None, third), ("S01", half, None)]
        rows += [(s, None, None) for s in self.stocks[2:]]
        self.periods = pd.DataFrame(rows, columns=["symbol", "start_date", "end_date"])
        self.market = MARKET

    def panel(self, freq: str = "W-FRI"):
        from trading.modeling.panel import build_panel

        return build_panel(
            self.close, self.close_raw, self.volume, self.periods, self.stocks, self.market, freq
        )


@pytest.fixture
def bars() -> Bars:
    return Bars()


@pytest.fixture
def test_start() -> date:
    return date(2017, 6, 1)
