"""Upsert tests: run against a migrated database (CI, or locally with --env-file .env)."""

import os
from datetime import date

import pandas as pd
import pytest
import sqlalchemy as sa

from trading.alpaca_bars import COLUMNS
from trading.load_bars import replace_bars, upsert_bars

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


def bars(close, adjustment="raw"):
    rows = [
        ["ZZTEST", date(2016, 1, 4), adjustment, 1, 2, 0.5, close, 1000, 10, 1.2, "sip"],
        ["ZZTEST", date(2016, 1, 5), adjustment, 1, 2, 0.5, close, 1000, None, None, "sip"],
    ]
    return pd.DataFrame(rows, columns=COLUMNS)


def closes(conn, adjustment="raw"):
    return (
        conn.execute(
            sa.text(
                "SELECT close FROM daily_bars "
                "WHERE symbol = 'ZZTEST' AND adjustment = :a ORDER BY date"
            ),
            {"a": adjustment},
        )
        .scalars()
        .all()
    )


def test_upsert_inserts(conn):
    assert upsert_bars(conn, bars(1.5)) == 2
    assert [float(c) for c in closes(conn)] == [1.5, 1.5]


def test_rerun_updates_instead_of_duplicating(conn):
    upsert_bars(conn, bars(1.5))
    upsert_bars(conn, bars(1.75))
    assert [float(c) for c in closes(conn)] == [1.75, 1.75]


def test_raw_and_adjusted_kept_separately(conn):
    upsert_bars(conn, bars(1.5, "raw"))
    upsert_bars(conn, bars(1.4, "all"))
    assert [float(c) for c in closes(conn, "raw")] == [1.5, 1.5]
    assert [float(c) for c in closes(conn, "all")] == [1.4, 1.4]


def test_empty_frame_is_noop(conn):
    assert upsert_bars(conn, pd.DataFrame(columns=COLUMNS)) == 0


def test_replace_bars_deletes_rows_not_reloaded(conn):
    upsert_bars(conn, bars(1.5))
    one_day = bars(2.0).iloc[:1]
    assert replace_bars(conn, ["ZZTEST"], one_day) == 1
    assert [float(c) for c in closes(conn)] == [2.0]
