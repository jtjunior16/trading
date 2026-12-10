"""load_prices tests: run against a migrated database (CI, or locally with --env-file .env)."""

import os
from datetime import date

import pandas as pd
import pytest
import sqlalchemy as sa

from trading.alpaca_bars import COLUMNS
from trading.data import load_fields, load_membership, load_prices
from trading.load_bars import upsert_bars

DATABASE_URL = os.environ.get("DATABASE_URL")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="DATABASE_URL not set")


@pytest.fixture
def conn():
    engine = sa.create_engine(DATABASE_URL)
    with engine.connect() as c:
        tx = c.begin()
        yield c
        tx.rollback()
    engine.dispose()


def bar(symbol, d, close, adjustment="all"):
    return [symbol, d, adjustment, close, close, close, close, 100, None, None, "sip"]


def test_load_prices_wide_with_gaps(conn):
    rows = [
        bar("ZZA", date(2016, 1, 4), 10),
        bar("ZZA", date(2016, 1, 5), 11),
        bar("ZZB", date(2016, 1, 5), 20),
        bar("ZZA", date(2016, 1, 5), 99, adjustment="raw"),
    ]
    upsert_bars(conn, pd.DataFrame(rows, columns=COLUMNS))
    wide = load_prices(conn, ["ZZA", "ZZB", "ZZNONE"])
    assert list(wide.columns) == ["ZZA", "ZZB", "ZZNONE"]
    assert list(wide.index) == [pd.Timestamp("2016-01-04"), pd.Timestamp("2016-01-05")]
    assert wide.loc["2016-01-05", "ZZA"] == 11.0  # adjusted, not the raw 99
    assert pd.isna(wide.loc["2016-01-04", "ZZB"])
    assert wide["ZZNONE"].isna().all()


def test_load_prices_date_filter(conn):
    rows = [bar("ZZA", date(2016, 1, d), d) for d in (4, 5, 6)]
    upsert_bars(conn, pd.DataFrame(rows, columns=COLUMNS))
    wide = load_prices(conn, ["ZZA"], start=date(2016, 1, 5), end=date(2016, 1, 5))
    assert wide["ZZA"].tolist() == [5.0]


def test_load_prices_rejects_bad_field(conn):
    with pytest.raises(ValueError):
        load_prices(conn, ["ZZA"], field="close; DROP TABLE daily_bars")


def test_load_fields_returns_aligned_tables(conn):
    rows = [
        bar("ZZA", date(2016, 1, 4), 10),
        bar("ZZB", date(2016, 1, 5), 20),
        bar("ZZA", date(2016, 1, 5), 99, adjustment="raw"),
    ]
    upsert_bars(conn, pd.DataFrame(rows, columns=COLUMNS))
    out = load_fields(conn, ["close", "volume"], ["ZZA", "ZZB"])
    assert set(out) == {"close", "volume"}
    assert out["close"].index.equals(out["volume"].index)
    assert out["close"].loc["2016-01-05", "ZZB"] == 20.0
    assert out["volume"].loc["2016-01-04", "ZZA"] == 100.0
    raw = load_fields(conn, ["close"], ["ZZA"], adjustment="raw")
    assert raw["close"]["ZZA"].dropna().tolist() == [99.0]


def test_load_fields_rejects_bad_fields(conn):
    with pytest.raises(ValueError):
        load_fields(conn, ["close", "close; DROP TABLE daily_bars"])
    with pytest.raises(ValueError):
        load_fields(conn, [])


def test_load_membership_since(conn):
    conn.execute(sa.text("DELETE FROM sp500_membership"))
    conn.execute(
        sa.text(
            "INSERT INTO sp500_membership (symbol, start_date, end_date, name) VALUES "
            "('OLDX', NULL, '2015-06-01', 'Old'), ('MIDX', '2014-01-02', '2018-03-01', 'Mid'), "
            "('NOWX', '2019-01-02', NULL, 'Now')"
        )
    )
    df = load_membership(conn, since=date(2016, 1, 1))
    assert df["symbol"].tolist() == ["MIDX", "NOWX"]
    assert df.loc[1, "end_date"] is None
    assert df.loc[0, "end_date"] == date(2018, 3, 1)
    assert len(load_membership(conn)) == 3
