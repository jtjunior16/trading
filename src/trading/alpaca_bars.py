"""Fetch daily bars from Alpaca and shape them into rows for the daily_bars table."""

from datetime import date, datetime, time
from zoneinfo import ZoneInfo

import pandas as pd
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

MARKET_TZ = ZoneInfo("America/New_York")
ADJUSTMENTS = ("raw", "all")
COLUMNS = [
    "symbol",
    "date",
    "adjustment",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "trade_count",
    "vwap",
    "feed",
]


def fetch_daily_bars(
    client: StockHistoricalDataClient,
    symbols: list[str],
    start: date,
    end: date,
    adjustment: str,
    feed: str,
) -> pd.DataFrame:
    """Daily bars for `symbols` from `start` up to, but not including, `end`.

    `end` is exclusive so callers can pass today and get only completed sessions.
    The SDK follows Alpaca's pagination itself.
    """
    if adjustment not in ADJUSTMENTS:
        raise ValueError(f"adjustment must be one of {ADJUSTMENTS}, got {adjustment!r}")
    request = StockBarsRequest(
        symbol_or_symbols=symbols,
        timeframe=TimeFrame.Day,
        start=datetime.combine(start, time.min, MARKET_TZ),
        end=datetime.combine(end, time.min, MARKET_TZ),
        adjustment=Adjustment(adjustment),
        feed=DataFeed(feed),
    )
    df = to_daily_frame(client.get_stock_bars(request).df, adjustment, feed)
    # Alpaca treats `end` as inclusive, and daily bars are stamped exactly at midnight,
    # so the bar for `end` itself (e.g. today's unfinished session) comes back. Drop it.
    return df[df["date"] < end].reset_index(drop=True)


def to_daily_frame(raw: pd.DataFrame, adjustment: str, feed: str) -> pd.DataFrame:
    """Convert the SDK's (symbol, timestamp)-indexed frame into daily_bars rows.

    Alpaca stamps daily bars at midnight New York time (shown in UTC), so the
    trading date is the timestamp converted to New York time.
    """
    if raw.empty:
        return pd.DataFrame(columns=COLUMNS)
    df = raw.reset_index()
    ts = pd.to_datetime(df["timestamp"], utc=True)
    df["date"] = ts.dt.tz_convert(MARKET_TZ).dt.date
    df["adjustment"] = adjustment
    df["feed"] = feed
    for col in ("trade_count", "vwap"):
        if col not in df:
            df[col] = None
    df["trade_count"] = df["trade_count"].astype("Int64")
    df = df[COLUMNS].sort_values(["symbol", "date"], ignore_index=True)
    # Nullable columns go to the database as None, not NaN/NA.
    return df.astype(object).where(df.notna(), None)
