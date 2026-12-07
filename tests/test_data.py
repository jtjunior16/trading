"""load_prices tests: run against a migrated database (CI, or locally with --env-file .env)."""

import os
from datetime import date

import pandas as pd
import pytest
import sqlalchemy as sa

from trading.alpaca_bars import COLUMNS
from trading.data import load_prices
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
