"""Weekly panel: daily bars resampled to one row per week, plus the daily data features need.

A week's row is labelled with its last trading day (normally Friday; Thursday in
a week with a Friday holiday), so it lines up with the backtest engine's daily
index: a signal on that date trades at the next day's close.

Weekly closes take each symbol's last close within the week, so a stock whose
history ends on a Tuesday has that Tuesday's close in its final week and NaN
after. Dollar volume is the week's sum of raw close x raw volume.
"""

from dataclasses import dataclass, field

import pandas as pd

from trading.fundamentals import build_tables
from trading.sp500 import membership_mask


@dataclass(frozen=True)
class Panel:
    """Everything feature and target functions read. Stocks and market symbols are separate."""

    daily_close: pd.DataFrame  # days x stocks, adjusted closes
    daily_dollar_volume: pd.DataFrame  # days x stocks, raw close x raw volume
    market_daily: pd.DataFrame  # days x market symbols (ETFs), adjusted closes
    close: pd.DataFrame  # weeks x stocks, adjusted
    dollar_volume: pd.DataFrame  # weeks x stocks, summed over the week
    market_close: pd.DataFrame  # weeks x market symbols, adjusted
    tradable: pd.DataFrame  # weeks x stocks, True while an index member on that date
    daily_close_raw: pd.DataFrame | None = None  # days x stocks, unadjusted
    close_raw: pd.DataFrame | None = None  # weeks x stocks, unadjusted
    fund: dict[str, pd.DataFrame] = field(default_factory=dict)  # trading.fundamentals tables
    sector: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))  # stock -> FF12

    @property
    def weeks(self) -> pd.DatetimeIndex:
        return self.close.index

    @property
    def returns(self) -> pd.DataFrame:
        """Weekly stock returns; NaN across a gap."""
        return self.close.pct_change(fill_method=None)

    @property
    def daily_returns(self) -> pd.DataFrame:
        return self.daily_close.pct_change(fill_method=None)


def week_ends(dates: pd.DatetimeIndex, freq: str = "W-FRI") -> pd.DatetimeIndex:
    """The last trading day in each week of `dates`."""
    s = pd.Series(dates, index=dates)
    return pd.DatetimeIndex(s.groupby(dates.to_period(freq)).max().to_numpy(), name=dates.name)


def _weekly(daily: pd.DataFrame, ends: pd.DatetimeIndex, freq: str, how: str) -> pd.DataFrame:
    grouped = daily.groupby(daily.index.to_period(freq))
    out = grouped.last() if how == "last" else grouped.sum(min_count=1)
    out.index = ends
    return out


def build_panel(
    close: pd.DataFrame,
    close_raw: pd.DataFrame,
    volume_raw: pd.DataFrame,
    periods: pd.DataFrame,
    stocks: list[str],
    market: list[str],
    freq: str = "W-FRI",
    facts: pd.DataFrame | None = None,
    symbol_cik: dict[str, int] | None = None,
    sector: pd.Series | None = None,
) -> Panel:
    """Build the panel from daily wide tables (dates x symbols).

    close: adjusted closes for every stock and market symbol.
    close_raw, volume_raw: unadjusted closes and volumes, for dollar volume.
    periods: S&P 500 membership periods (`trading.data.load_membership`).
    stocks / market: which columns are stocks (the universe) and which are
        market symbols used only for market-wide features.
    facts, symbol_cik: `fundamentals` rows and member symbol -> CIK, for the
        fundamental tables (trading.fundamentals); omitted, they stay empty.
    sector: stock -> Fama-French 12 industry (trading.sectors).
    """
    close = close.sort_index()
    dates = close.index
    missing = [s for s in market if s not in close.columns]
    if missing:
        raise ValueError(f"market symbols with no prices: {missing}")
    stocks = [s for s in stocks if s in close.columns]
    daily_close = close[stocks]
    dv = close_raw.reindex(index=dates, columns=stocks) * volume_raw.reindex(
        index=dates, columns=stocks
    )
    ends = week_ends(dates, freq)
    tradable = membership_mask(periods, ends).reindex(columns=stocks, fill_value=False)
    daily_raw = close_raw.reindex(index=dates, columns=stocks)
    weekly_raw = _weekly(daily_raw, ends, freq, "last")
    fund = {}
    if facts is not None and symbol_cik:
        fund = build_tables(facts, symbol_cik, ends, daily_close, daily_raw, weekly_raw)
    return Panel(
        daily_close=daily_close,
        daily_dollar_volume=dv,
        market_daily=close[market],
        close=_weekly(daily_close, ends, freq, "last"),
        dollar_volume=_weekly(dv, ends, freq, "sum"),
        market_close=_weekly(close[market], ends, freq, "last"),
        tradable=tradable.astype(bool),
        daily_close_raw=daily_raw,
        close_raw=weekly_raw,
        fund=fund,
        sector=(sector if sector is not None else pd.Series(dtype=float)).reindex(stocks),
    )
