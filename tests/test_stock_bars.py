"""Stitching, membership bounding and coverage on small hand-built bar tables."""

from datetime import date

import pandas as pd
import pytest

from trading.alpaca_bars import COLUMNS
from trading.load_bars import load_predecessors
from trading.stock_bars import (
    bound_to_membership,
    coverage,
    repair_spinoffs,
    stitch_predecessors,
)

CAL = pd.bdate_range("2020-01-01", "2020-03-31")  # 65 sessions, no holidays


def days(start, end):
    return [d.date() for d in CAL if pd.Timestamp(start) <= d <= pd.Timestamp(end)]


def bars(symbol, dates, close=10.0, adj_factor=1.0):
    """Rows for both adjustments; adjusted close = raw close x adj_factor."""
    rows = []
    for d in dates:
        for adjustment, c in (("raw", close), ("all", close * adj_factor)):
            rows.append([symbol, d, adjustment, c, c, c, c, 100, 1, c, "sip"])
    return pd.DataFrame(rows, columns=COLUMNS)


def periods(*rows):
    return pd.DataFrame(rows, columns=["symbol", "start_date", "end_date"])


def closes(df, symbol, adjustment="all"):
    sel = df[(df.symbol == symbol) & (df.adjustment == adjustment)].sort_values("date")
    return dict(zip(sel.date, sel.close.astype(float), strict=True))


# ------------------------------------------------------------------ stitching


def test_predecessor_fills_before_first_bar_with_zero_return_seam():
    old = bars("OLD", days("2020-01-01", "2020-01-31"), close=20.0, adj_factor=0.5)
    new = bars("NEW", days("2020-02-03", "2020-03-31"), close=30.0, adj_factor=0.9)
    out = stitch_predecessors(pd.concat([old, new]), {"NEW": [("OLD", None)]}, CAL)
    c = closes(out, "NEW")
    assert min(c) == date(2020, 1, 1) and max(c) == date(2020, 3, 31)
    # Adjusted segment rescaled so the close doesn't move across the seam (27 = 30 x 0.9).
    assert c[date(2020, 1, 31)] == pytest.approx(27.0)
    assert c[date(2020, 2, 3)] == pytest.approx(27.0)
    # Raw prices stay as traded.
    assert closes(out, "NEW", "raw")[date(2020, 1, 31)] == 20.0
    # The predecessor's own rows are untouched.
    assert closes(out, "OLD")[date(2020, 1, 31)] == 10.0


def test_predecessor_bars_after_seam_ignored():
    """The old ticker was reused after the rename (LB, FOXA): only dates before count."""
    old = bars("OLD", days("2020-01-01", "2020-03-31"), close=5.0)
    new = bars("NEW", days("2020-02-03", "2020-03-31"), close=30.0)
    out = stitch_predecessors(pd.concat([old, new]), {"NEW": [("OLD", None)]}, CAL)
    c = closes(out, "NEW", "raw")
    assert c[date(2020, 1, 31)] == 5.0 and c[date(2020, 2, 3)] == 30.0
    assert len(c) == len(CAL)


def test_own_bars_before_latest_run_replaced():
    """Own ticker used by another security earlier, then a gap (CTRA/Contura)."""
    other = bars("NEW", days("2020-01-01", "2020-01-10"), close=99.0)
    new = bars("NEW", days("2020-03-02", "2020-03-31"), close=30.0)
    old = bars("OLD", days("2020-01-01", "2020-02-28"), close=20.0)
    out = stitch_predecessors(pd.concat([other, new, old]), {"NEW": [("OLD", None)]}, CAL)
    c = closes(out, "NEW", "raw")
    assert 99.0 not in c.values()
    assert c[date(2020, 2, 28)] == 20.0 and c[date(2020, 3, 2)] == 30.0


def test_explicit_switch_date():
    """No gap between the other security and the member: the switch date decides."""
    other = bars("NEW", days("2020-01-01", "2020-02-14"), close=99.0)
    new = bars("NEW", days("2020-02-17", "2020-03-31"), close=30.0)
    old = bars("OLD", days("2020-01-01", "2020-02-14"), close=20.0)
    preds = {"NEW": [("OLD", date(2020, 2, 17))]}
    out = stitch_predecessors(pd.concat([other, new, old]), preds, CAL)
    c = closes(out, "NEW", "raw")
    assert 99.0 not in c.values() and len(c) == len(CAL)


def test_symbol_without_own_bars_takes_all_predecessor_bars():
    old = bars("WTW", days("2020-01-01", "2020-03-31"), close=50.0)
    out = stitch_predecessors(old, {"WLTW": [("WTW", None)]}, CAL)
    assert closes(out, "WLTW") == closes(out, "WTW")


# ------------------------------------------------------------------- bounding


def test_reused_ticker_after_gap_dropped():
    company = bars("X", days("2020-01-01", "2020-01-31"))
    reuse = bars("X", days("2020-03-16", "2020-03-31"), close=1.0)
    per = periods(("X", None, date(2020, 1, 31)))
    kept, dropped = bound_to_membership(pd.concat([company, reuse]), per, CAL)
    assert max(kept.date) == date(2020, 1, 31)
    assert dropped.to_dict("records") == [
        {"symbol": "X", "first": date(2020, 3, 16), "last": date(2020, 3, 31), "bars": 12}
    ]


def test_run_before_membership_dropped_and_short_gap_kept():
    earlier = bars("Y", days("2020-01-01", "2020-01-10"), close=1.0)
    company = bars("Y", days("2020-02-17", "2020-03-31"))
    company = company[company.date != date(2020, 3, 2)]  # one-day halt: not a gap
    per = periods(("Y", date(2020, 3, 2), None))
    kept, dropped = bound_to_membership(pd.concat([earlier, company]), per, CAL)
    assert min(kept.date) == date(2020, 2, 17)
    assert list(dropped.symbol) == ["Y"]


def test_removed_member_keeps_tail_then_capped():
    b = bars("Z", days("2020-01-01", "2020-03-31"))
    per = periods(("Z", None, date(2020, 1, 15)))
    kept, dropped = bound_to_membership(b, per, CAL, tail=10)
    # 2020-01-15 is session 10 (0-based); keep sessions before 10 + 10 = 20.
    assert max(kept.date) == CAL[19].date()
    assert dropped.iloc[0]["first"] == CAL[20].date()


def test_open_period_and_symbols_without_periods():
    b = pd.concat(
        [
            bars("A", days("2020-01-01", "2020-03-31")),
            bars("NOPE", days("2020-01-01", "2020-01-01")),
        ]
    )
    kept, _ = bound_to_membership(b, periods(("A", date(2020, 2, 3), None)), CAL)
    assert set(kept.symbol) == {"A"} and len(kept) == 2 * len(CAL)


def test_rejoining_member_keeps_both_runs():
    b = pd.concat(
        [bars("R", days("2020-01-01", "2020-01-17")), bars("R", days("2020-03-02", "2020-03-31"))]
    )
    per = periods(("R", None, date(2020, 1, 20)), ("R", date(2020, 3, 2), None))
    kept, dropped = bound_to_membership(b, per, CAL)
    assert len(kept) == len(b) and dropped.empty


# ------------------------------------------------------------------- coverage


def test_coverage_counts_members_with_bars():
    per = periods(("A", None, None), ("B", None, date(2020, 1, 3)))
    bar_days = pd.DataFrame(
        {"symbol": ["A", "A", "B"], "date": days("2020-01-01", "2020-01-02") + [date(2020, 1, 1)]}
    )
    cal = pd.bdate_range("2020-01-01", "2020-01-03")
    daily, missing = coverage(per, bar_days, cal)
    assert daily["members"].tolist() == [2, 2, 1]
    assert daily["priced"].tolist() == [2, 1, 0]
    assert missing.to_dict() == {"A": 1, "B": 1}


# --------------------------------------------------------------------- config


def test_project_predecessors():
    preds = load_predecessors()
    assert preds["CTRA"] == [("COG", date(2021, 10, 4))]  # explicit beats the rename
    assert preds["BBWI"] == [("LB", None)]
    assert preds["APTV"] == [("DLPH", None)]  # from ticker_renames


# ------------------------------------------------------------------ spin-offs


def series(symbol, raw, adj):
    rows = []
    for d, rc, ac in zip(days("2020-01-01", "2020-03-31"), raw, adj, strict=False):
        rows.append([symbol, d, "raw", rc, rc, rc, rc, 100, 1, rc, "sip"])
        rows.append([symbol, d, "all", ac, ac, ac, ac, 100, 1, ac, "sip"])
    return pd.DataFrame(rows, columns=COLUMNS)


def test_inverted_spinoff_adjustment_repaired():
    # Raw drops 40% on the ex-date (day 3); Alpaca's adjusted series shows -70%.
    raw = [100, 101, 100, 60, 61]
    adj = [200, 202, 200, 60, 61]
    out, events = repair_spinoffs(series("RTX", raw, adj))
    c = list(closes(out, "RTX").values())
    assert c[3] == pytest.approx(c[2])  # ex-date return is now zero
    assert c[4] / c[3] == pytest.approx(61 / 60)  # later days untouched
    assert c[1] / c[0] == pytest.approx(1.01)  # earlier returns preserved
    assert list(closes(out, "RTX", "raw").values()) == raw
    assert events[["symbol", "date"]].to_dict("records") == [
        {"symbol": "RTX", "date": date(2020, 1, 6)}
    ]
    assert events.loc[0, "adj_return"] == pytest.approx(-0.7)


def test_correct_split_and_dividends_untouched():
    # 2:1 split on day 2 (raw halves, adjusted continuous), small dividend on day 4.
    raw = [100, 102, 51, 52, 51.5]
    adj = [49, 49.98, 50, 50.98, 51.5]
    b = series("SPLT", raw, adj)
    out, events = repair_spinoffs(b)
    assert events.empty
    assert closes(out, "SPLT") == closes(b, "SPLT")


def test_two_spinoffs_compose():
    raw = [100, 50, 50, 25]
    adj = [400, 100, 100, 25]
    out, events = repair_spinoffs(series("TWO", raw, adj))
    c = list(closes(out, "TWO").values())
    assert len(events) == 2
    assert c == pytest.approx([25, 25, 25, 25])
