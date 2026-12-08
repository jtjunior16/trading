"""Delisting-return rules on small hand-built tables."""

from datetime import date

import pandas as pd
import pytest

from trading.delistings import delist_return_series, delisting_returns, load_overrides

ACTION_COLS = [
    "type",
    "symbol",
    "new_symbol",
    "cash_rate",
    "stock_rate",
    "process_date",
    "effective_date",
]
LAST = date(2022, 10, 27)


def ends(*rows):
    """(symbol, last_close, still_trading) rows, all ending on LAST."""
    return pd.DataFrame(
        [(s, LAST, c, t) for s, c, t in rows],
        columns=["symbol", "last_date", "last_close", "still_trading"],
    )


def actions(*rows):
    return pd.DataFrame(list(rows), columns=ACTION_COLS)


def removals(*rows):
    return pd.DataFrame(list(rows), columns=["symbol", "effective_date", "reason"])


def no_price(symbol, day):
    return None


def run(e, a=None, r=None, close=no_price, **kw):
    out = delisting_returns(
        e, a if a is not None else actions(), r if r is not None else removals(), close, **kw
    )
    return out.set_index("symbol")


def test_still_trading_is_zero():
    out = run(ends(("X", 10.0, True)))
    assert out.loc["X", "delist_return"] == 0.0 and out.loc["X", "source"] == "still_trading"


def test_cash_merger():
    a = actions(("cash_merger", "TWTR", None, 54.20, None, date(2022, 10, 28), date(2022, 10, 28)))
    out = run(ends(("TWTR", 53.70, False)), a)
    assert out.loc["TWTR", "delist_return"] == pytest.approx(54.20 / 53.70 - 1)
    assert out.loc["TWTR", "source"] == "cash_merger"


def test_stock_and_cash_merger_uses_acquirer_close():
    a = actions(
        (
            "stock_and_cash_merger",
            "AGN",
            "ABBV",
            120.3,
            0.866,
            date(2022, 10, 31),
            date(2022, 10, 31),
        )
    )
    seen = {}

    def close(symbol, day):
        seen[symbol] = day
        return 84.0

    out = run(ends(("AGN", 193.0, False)), a, close=close)
    assert out.loc["AGN", "delist_return"] == pytest.approx((120.3 + 0.866 * 84.0) / 193.0 - 1)
    assert seen == {"ABBV": date(2022, 10, 31)}


def test_out_of_window_or_out_of_range_actions_ignored():
    a = actions(
        ("cash_merger", "X", None, 99.0, None, date(2023, 6, 1), None),  # months later
        ("cash_merger", "X", None, 1.0, None, date(2022, 10, 28), None),  # -90%: bad data
    )
    r = removals(("X", date(2022, 10, 28), "Big Co acquired X."))
    out = run(ends(("X", 10.0, False)), a, r)
    assert out.loc["X", "source"] == "wikipedia_continues"
    assert "out of range" in out.loc["X", "detail"]


def test_stock_merger_without_acquirer_price_falls_back():
    a = actions(("stock_merger", "X", "FOREIGN", None, 2.0, date(2022, 10, 28), None))
    r = removals(("X", date(2022, 10, 28), "Foreign Co acquired X."))
    out = run(ends(("X", 10.0, False)), a, r)
    assert out.loc["X", "delist_return"] == 0.0
    assert "no price for FOREIGN" in out.loc["X", "detail"]


def test_name_change_and_worthless_removal():
    a = actions(
        ("name_change", "OLD", "NEW", None, None, date(2022, 10, 28), None),
        ("worthless_removal", "BUST", None, None, None, date(2022, 11, 15), None),
    )
    out = run(ends(("OLD", 5.0, False), ("BUST", 0.1, False)), a)
    assert out.loc["OLD", ["delist_return", "source"]].tolist() == [0.0, "name_change"]
    assert out.loc["BUST", ["delist_return", "source"]].tolist() == [-1.0, "worthless_removal"]


def test_wikipedia_reasons_and_default():
    r = removals(
        ("SIVB", date(2022, 11, 1), "The FDIC placed Silicon Valley Bank into receivership."),
        ("ACQ", date(2022, 11, 1), "Big Co acquired Acq Inc."),
        ("MKT", date(2022, 11, 1), "Market capitalization changes."),
        ("FAR", date(2021, 1, 4), "Big Co acquired Far Inc."),  # too far from the last bar
    )
    e = ends(("SIVB", 106.0, False), ("ACQ", 50.0, False), ("MKT", 5.0, False), ("FAR", 5.0, False))
    out = run(e, r=r)
    assert out["delist_return"].to_dict() == {"SIVB": -1.0, "ACQ": 0.0, "MKT": -0.3, "FAR": -0.3}
    assert out.loc["MKT", "source"] == "default"


def test_override_wins():
    r = removals(("X", date(2022, 10, 28), "Market capitalization changes."))
    out = run(ends(("X", 10.0, False)), r=r, overrides={"X": 0.05})
    assert out.loc["X", ["delist_return", "source"]].tolist() == [0.05, "config"]


def test_series_shape_for_engine():
    s = delist_return_series(run(ends(("X", 10.0, True))).reset_index())
    assert s.to_dict() == {"X": 0.0}


def test_project_overrides():
    assert load_overrides()["PCP"] == 0.0
