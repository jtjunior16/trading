"""DB write test: runs against a migrated database (CI, or locally with --env-file .env)."""

import os
from datetime import date

import pandas as pd
import pytest
import sqlalchemy as sa

from trading.load_sp500 import write_tables
from trading.sp500 import Change, Member, build_membership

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


def test_write_tables_replaces_contents(conn):
    current = [Member("NEW", "New Co", "Energy", "Oil", date(2020, 1, 3), "0000000001")]
    changes = [Change(date(2020, 1, 3), "NEW", "New Co", "OLD", "Old Co", "Merger.")]
    periods, _ = build_membership(current, changes)
    info = pd.DataFrame(
        [("NEW", "Energy", "Oil", "0000000001")],
        columns=["symbol", "sector", "sub_industry", "cik"],
    )
    for _ in range(2):  # second run must replace, not append
        write_tables(conn, changes, periods, info)

    assert conn.execute(sa.text("SELECT count(*) FROM sp500_changes")).scalar() == 1
    rows = conn.execute(
        sa.text("SELECT symbol, start_date, end_date, sector FROM sp500_membership ORDER BY symbol")
    ).all()
    assert [tuple(r) for r in rows] == [
        ("NEW", date(2020, 1, 3), None, "Energy"),
        ("OLD", None, date(2020, 1, 3), None),
    ]


def test_end_before_start_rejected(conn):
    with pytest.raises(sa.exc.IntegrityError):
        conn.execute(
            sa.text(
                "INSERT INTO sp500_membership (symbol, start_date, end_date) "
                "VALUES ('X', '2020-01-02', '2020-01-01')"
            )
        )
