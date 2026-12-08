"""Corporate-action normalization, and the table round trip (with a database)."""

import os
from datetime import date

import pytest
import sqlalchemy as sa

from trading.load_corporate_actions import normalize, write_actions

RAW = {
    "cash_mergers": [
        {
            "id": "a1",
            "acquiree_symbol": "TWTR",
            "acquiree_cusip": "90184L102",
            "rate": 54.2,
            "process_date": "2022-10-28",
            "effective_date": "2022-10-28",
        },
    ],
    "stock_and_cash_mergers": [
        {
            "id": "a2",
            "acquiree_symbol": "AGN",
            "acquirer_symbol": "ABBV",
            "acquiree_rate": 2.0,
            "acquirer_rate": 1.732,
            "cash_rate": 240.6,
            "process_date": "2020-05-08",
            "effective_date": "2020-05-08",
        },
    ],
    "name_changes": [
        {"id": "a3", "old_symbol": "FBHS", "new_symbol": "FBIN", "process_date": "2022-12-15"},
        {"id": "a3", "old_symbol": "FBHS", "new_symbol": "FBIN", "process_date": "2022-12-15"},
    ],
    "worthless_removals": [{"id": "a4", "symbol": "BUST", "process_date": "2023-05-01"}],
    "spin_offs": [{"id": "ignored"}],
}


def test_normalize_maps_each_type():
    df = normalize(RAW).set_index("id")
    assert list(df.index) == ["a2", "a1", "a3", "a4"]  # sorted by date, duplicate dropped
    assert df.loc["a1", ["type", "symbol", "cash_rate"]].tolist() == ["cash_merger", "TWTR", 54.2]
    # Rates are per acquiree share.
    assert df.loc["a2", "stock_rate"] == pytest.approx(0.866)
    assert df.loc["a2", "cash_rate"] == pytest.approx(120.3)
    assert df.loc["a2", "new_symbol"] == "ABBV"
    assert df.loc["a3", ["symbol", "new_symbol"]].tolist() == ["FBHS", "FBIN"]
    assert df.loc["a4", "type"] == "worthless_removal"
    assert df.loc["a1", "process_date"] == date(2022, 10, 28)
    assert df.loc["a3", "effective_date"] is None


DATABASE_URL = os.environ.get("DATABASE_URL")


@pytest.mark.skipif(not DATABASE_URL, reason="DATABASE_URL not set")
def test_write_actions_replaces_table():
    engine = sa.create_engine(DATABASE_URL)
    with engine.connect() as conn:
        tx = conn.begin()
        try:
            write_actions(conn, normalize(RAW))
            assert write_actions(conn, normalize({"name_changes": RAW["name_changes"]})) == 1
            rows = conn.execute(sa.text("SELECT id, type FROM corporate_actions")).all()
            assert rows == [("a3", "name_change")]
            with pytest.raises(sa.exc.IntegrityError):
                conn.execute(
                    sa.text(
                        "INSERT INTO corporate_actions (id, type, symbol, process_date) "
                        "VALUES ('x', 'spin_off', 'X', '2020-01-02')"
                    )
                )
        finally:
            tx.rollback()
    engine.dispose()
