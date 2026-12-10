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
        self.symbol_cik = {s: 1000 + i for i, s in enumerate(self.stocks)}
        self.sector = pd.Series({s: 1 + i % 3 for i, s in enumerate(self.stocks)})
        self.facts = synthetic_facts(self.symbol_cik.values(), rng)

    def panel(self, freq: str = "W-FRI", facts: pd.DataFrame | None = None):
        from trading.modeling.panel import build_panel

        return build_panel(
            self.close,
            self.close_raw,
            self.volume,
            self.periods,
            self.stocks,
            self.market,
            freq,
            facts=self.facts if facts is None else facts,
            symbol_cik=self.symbol_cik,
            sector=self.sector,
        )


def synthetic_facts(ciks, rng, first="2014-03-31", last="2018-06-30") -> pd.DataFrame:
    """Quarterly 10-Q / annual 10-K facts like EDGAR's: calendar fiscal years.

    Revenue, gross profit, operating income and net income as 3-month values plus
    the annual; operating cash flow year-to-date only (as companies report it);
    balance-sheet items and shares at each quarter end. 10-Qs are filed 35 days
    after the quarter, 10-Ks 55 days after the year.
    """
    rows = []
    ends = pd.date_range(first, last, freq="QE")
    for cik in ciks:
        size = rng.uniform(1e9, 5e9)
        ytd = 0.0
        for end in ends:
            q_start = (end - pd.offsets.QuarterBegin(startingMonth=1)).normalize()
            year_start = pd.Timestamp(end.year, 1, 1)
            is_q4 = end.month == 12
            form = "10-K" if is_q4 else "10-Q"
            filed = end + pd.Timedelta(days=55 if is_q4 else 35)
            rev = size * rng.uniform(0.2, 0.3)
            flows = {
                "revenue": rev,
                "gross_profit": rev * 0.4,
                "operating_income": rev * 0.15,
                "net_income": rev * rng.uniform(-0.05, 0.15),
            }
            for item, v in flows.items():
                if not is_q4:  # 10-Ks report the year; Q4 is derived
                    rows.append((cik, item, q_start, end, form, filed, v))
            cfo = rev * rng.uniform(0.1, 0.2)
            ytd = cfo if end.month == 3 else ytd + cfo
            rows.append((cik, "op_cash_flow", year_start, end, form, filed, ytd))
            if is_q4:
                for item in flows:
                    year = sum(
                        r[6] for r in rows if r[0] == cik and r[1] == item and r[3].year == end.year
                    )
                    rows.append((cik, item, year_start, end, form, filed, year + flows[item]))
            for item, v in {
                "assets": size * 2,
                "liabilities": size * 1.2,
                "equity": size * 0.8,
                "shares": size / 50,
            }.items():
                rows.append((cik, item, end, end, form, filed, v * rng.uniform(0.98, 1.02)))
            size *= rng.uniform(0.99, 1.03)
    cols = ["cik", "item", "period_start", "period_end", "form", "filed", "value"]
    return pd.DataFrame(rows, columns=cols)


@pytest.fixture
def bars() -> Bars:
    return Bars()


@pytest.fixture
def test_start() -> date:
    return date(2017, 6, 1)
