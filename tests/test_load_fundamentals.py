"""Fundamentals tables and loader helpers. Database tests need DATABASE_URL."""

import os
from datetime import date

import pandas as pd
import pytest
import sqlalchemy as sa

from trading.load_fundamentals import coverage, load_edgar_config, write_tables

DATABASE_URL = os.environ.get("DATABASE_URL")
needs_db = pytest.mark.skipif(not DATABASE_URL, reason="DATABASE_URL not set")


@pytest.fixture
def conn():
    engine = sa.create_engine(DATABASE_URL)
    with engine.connect() as c:
        tx = c.begin()
        yield c
        tx.rollback()
    engine.dispose()


CIKS = pd.DataFrame(
    {
        "symbol": ["ZZA", "ZZB"],
        "cik": pd.array([9990001, None], dtype="Int64"),
        "match": ["name", "none"],
        "name": ["Zed A", "Zed Bank"],
        "sec_name": ["ZED A INC", None],
        "sic": pd.array([3571, None], dtype="Int64"),
        "sic_description": ["Electronic Computers", None],
    }
)


def facts_frame(**over):
    row = {
        "cik": 9990001,
        "item": "revenue",
        "period_start": date(2017, 1, 1),
        "period_end": date(2017, 12, 31),
        "form": "10-K",
        "filed": date(2018, 2, 20),
        "value": 100.0,
        "tag": "Revenues",
        "unit": "USD",
        "accn": "0000000000-18-000001",
    }
    row.update(over)
    return pd.DataFrame([row])


@needs_db
def test_write_tables_round_trip(conn):
    write_tables(conn, CIKS, facts_frame())
    c = pd.read_sql("SELECT * FROM company_ciks ORDER BY symbol", conn)
    assert c["symbol"].tolist() == ["ZZA", "ZZB"]
    assert pd.isna(c.loc[1, "cik"]) and c.loc[1, "match"] == "none"
    f = pd.read_sql("SELECT * FROM fundamentals", conn)
    assert len(f) == 1 and f.loc[0, "value"] == 100.0


@needs_db
def test_value_filed_before_its_period_ends_is_rejected(conn):
    with pytest.raises(sa.exc.IntegrityError):
        write_tables(conn, CIKS, facts_frame(filed=date(2017, 6, 1)))


@needs_db
def test_one_value_per_item_and_period(conn):
    dup = pd.concat([facts_frame(), facts_frame(value=101.0)], ignore_index=True)
    with pytest.raises(sa.exc.IntegrityError):
        write_tables(conn, CIKS, dup)


def test_coverage_counts_member_years_with_a_filing():
    periods = pd.DataFrame(
        {
            "symbol": ["ZZA", "ZZB"],
            "start_date": [None, None],
            "end_date": [date(2017, 6, 1), date(2017, 6, 1)],
        }
    )
    facts = pd.concat(
        [facts_frame(filed=date(2016, 3, 1)), facts_frame(item="assets", filed=date(2017, 3, 1))]
    )
    cov = coverage(CIKS, facts, periods, ["revenue", "assets"])
    # 4 member-years (2 symbols x 2016-2017); ZZA has revenue in 2016, assets in 2017.
    assert cov["revenue"] == 0.25 and cov["assets"] == 0.25


def test_project_config_has_items_and_overrides():
    cfg = load_edgar_config()
    assert {"revenue", "net_income", "assets", "equity", "shares"} <= set(cfg["items"])
    assert cfg["cik_overrides"]["FRC"] is None and cfg["cik_overrides"]["CA"] == 356028
