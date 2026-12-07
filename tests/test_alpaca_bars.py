from datetime import date
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

from trading.alpaca_bars import COLUMNS, fetch_daily_bars, to_daily_frame


def sdk_frame():
    """Shaped like BarSet.df from alpaca-py: (symbol, timestamp) index, UTC timestamps."""
    idx = pd.MultiIndex.from_tuples(
        [
            ("SPY", pd.Timestamp("2016-01-05T05:00:00Z")),
            ("SPY", pd.Timestamp("2016-01-04T05:00:00Z")),
            # Summer: midnight New York is 04:00 UTC.
            ("GLD", pd.Timestamp("2016-07-01T04:00:00Z")),
        ],
        names=["symbol", "timestamp"],
    )
    return pd.DataFrame(
        {
            "open": [201.4, 200.5, 128.0],
            "high": [202.0, 201.0, 129.0],
            "low": [200.0, 198.0, 127.5],
            "close": [201.4, 201.0, 128.6],
            "volume": [110e6, 225e6, 9e6],
            "trade_count": [500_000.0, 900_000.0, float("nan")],
            "vwap": [201.1, 200.2, 128.3],
        },
        index=idx,
    )


def test_to_daily_frame_shapes_rows():
    df = to_daily_frame(sdk_frame(), "raw", "sip")
    assert list(df.columns) == COLUMNS
    assert list(zip(df["symbol"], df["date"], strict=True)) == [
        ("GLD", date(2016, 7, 1)),
        ("SPY", date(2016, 1, 4)),
        ("SPY", date(2016, 1, 5)),
    ]
    assert set(df["adjustment"]) == {"raw"}
    assert set(df["feed"]) == {"sip"}
    assert df.loc[0, "trade_count"] is None  # NaN becomes None for the database
    assert df.loc[1, "trade_count"] == 900_000


def test_to_daily_frame_empty():
    df = to_daily_frame(pd.DataFrame(), "all", "sip")
    assert df.empty
    assert list(df.columns) == COLUMNS


def test_fetch_builds_request_and_tags_rows():
    client = MagicMock()
    client.get_stock_bars.return_value = SimpleNamespace(df=sdk_frame())
    df = fetch_daily_bars(client, ["SPY", "GLD"], date(2016, 1, 1), date(2026, 12, 7), "all", "sip")

    req = client.get_stock_bars.call_args.args[0]
    assert req.symbol_or_symbols == ["SPY", "GLD"]
    assert req.adjustment.value == "all"
    assert req.feed.value == "sip"
    assert req.start.date() == date(2016, 1, 1)
    assert req.end.date() == date(2026, 12, 7)
    assert set(df["adjustment"]) == {"all"}


def test_fetch_excludes_end_date():
    """A bar dated `end` (today's unfinished session) must not be loaded."""
    client = MagicMock()
    client.get_stock_bars.return_value = SimpleNamespace(df=sdk_frame())
    df = fetch_daily_bars(client, ["SPY"], date(2016, 1, 1), date(2016, 1, 5), "raw", "sip")
    assert list(df["date"]) == [date(2016, 1, 4)]


def test_fetch_rejects_unknown_adjustment():
    with pytest.raises(ValueError):
        fetch_daily_bars(MagicMock(), ["SPY"], date(2016, 1, 1), date(2016, 2, 1), "split", "sip")
