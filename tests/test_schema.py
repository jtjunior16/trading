"""Schema tests: run against a migrated database (CI, or locally with --env-file .env)."""

import os
from datetime import date

import pytest
import sqlalchemy as sa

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


def _bar(**overrides):
    row = {
        "symbol": "TEST",
        "date": date(2016, 1, 4),
        "adjustment": "raw",
        "open": 1,
        "high": 2,
        "low": 0.5,
        "close": 1.5,
        "volume": 1000,
        "feed": "sip",
    }
    row.update(overrides)
    return row


INSERT = sa.text(
    "INSERT INTO daily_bars (symbol, date, adjustment, open, high, low, close, volume, feed) "
    "VALUES (:symbol, :date, :adjustment, :open, :high, :low, :close, :volume, :feed)"
)


def test_raw_and_adjusted_rows_coexist(conn):
    conn.execute(INSERT, _bar(adjustment="raw"))
    conn.execute(INSERT, _bar(adjustment="all"))
    n = conn.execute(sa.text("SELECT count(*) FROM daily_bars WHERE symbol = 'TEST'")).scalar()
    assert n == 2


def test_duplicate_key_rejected(conn):
    conn.execute(INSERT, _bar())
    with pytest.raises(sa.exc.IntegrityError):
        conn.execute(INSERT, _bar())


@pytest.mark.parametrize("field,value", [("adjustment", "split"), ("feed", "otc")])
def test_check_constraints(conn, field, value):
    with pytest.raises(sa.exc.IntegrityError):
        conn.execute(INSERT, _bar(**{field: value}))
