"""Point-in-time fundamentals: quarters, TTM, balance-sheet as-of values, splits, sectors."""

import numpy as np
import pandas as pd
import pytest

from trading.fundamentals import (
    as_of,
    flow_events,
    quarters,
    split_factor,
    stock_events,
)
from trading.modeling.transforms import normalize_within
from trading.sectors import ff12, symbol_sectors


def flows(rows):
    """[(start, end, filed, value)] -> rows frame."""
    return pd.DataFrame(rows, columns=["period_start", "period_end", "filed", "value"])


# A calendar-year company that reports cash flow only year to date (like most do).
YTD_ONLY = flows(
    [
        ("2017-01-01", "2017-03-31", "2017-05-01", 10.0),
        ("2017-01-01", "2017-06-30", "2017-08-01", 25.0),
        ("2017-01-01", "2017-09-30", "2017-11-01", 45.0),
        ("2017-01-01", "2017-12-31", "2018-02-20", 70.0),
        ("2018-01-01", "2018-03-31", "2018-05-01", 12.0),
    ]
)


def test_quarters_from_year_to_date_differences():
    q = quarters(YTD_ONLY)
    assert q["value"].tolist() == [10.0, 15.0, 20.0, 25.0, 12.0]
    # Q4 (70 - 45) is known only when the 10-K is filed.
    assert q.loc[q["end"] == "2017-12-31", "filed"].iloc[0] == pd.Timestamp("2018-02-20")


def test_direct_three_month_values_win_and_q4_from_annual_minus_quarters():
    rows = flows(
        [
            ("2017-01-01", "2017-03-31", "2017-05-01", 10.0),
            ("2017-04-01", "2017-06-30", "2017-08-01", 11.0),
            ("2017-01-01", "2017-06-30", "2017-08-01", 99.0),  # inconsistent YTD: direct wins
            ("2017-07-01", "2017-09-30", "2017-11-01", 12.0),
            ("2017-01-01", "2017-12-31", "2018-02-20", 46.0),  # no 9-month value filed
        ]
    )
    q = quarters(rows)
    assert q["value"].tolist() == [10.0, 11.0, 12.0, 13.0]


def test_ttm_rolls_with_each_filing_and_keeps_the_prior_year():
    rows = flows(
        [
            (f"{y}-{m:02d}-01", end, filed, v)
            for y, quarters_ in (
                (2016, [(1, "2016-03-31", "2016-05-01", 1), (4, "2016-06-30", "2016-08-01", 2),
                        (7, "2016-09-30", "2016-11-01", 3), (10, "2016-12-31", "2017-02-20", 4)]),
                (2017, [(1, "2017-03-31", "2017-05-01", 5), (4, "2017-06-30", "2017-08-01", 6),
                        (7, "2017-09-30", "2017-11-01", 7), (10, "2017-12-31", "2018-02-20", 8)]),
            )
            for m, end, filed, v in quarters_
        ]
    )  # fmt: skip
    ev = flow_events(rows).set_index("filed")
    assert ev.loc["2017-02-20", "ttm"] == 10  # 1+2+3+4
    assert ev.loc["2017-05-01", "ttm"] == 14  # 2+3+4+5
    assert ev.loc["2018-02-20", "ttm"] == 26 and ev.loc["2018-02-20", "ttm_prev"] == 10
    assert ev.loc["2018-02-20", "q_last"] == 8 and ev.loc["2018-02-20", "q_yago"] == 4


def test_annual_only_company_uses_the_annual_value():
    rows = flows(
        [
            ("2016-01-01", "2016-12-31", "2017-02-20", 100.0),
            ("2017-01-01", "2017-12-31", "2018-02-20", 120.0),
        ]
    )
    ev = flow_events(rows).set_index("filed")
    assert ev.loc["2018-02-20", "ttm"] == 120 and ev.loc["2018-02-20", "ttm_prev"] == 100


def test_as_of_uses_only_filings_before_the_week_and_drops_stale_values():
    ev = flow_events(YTD_ONLY)
    weeks = pd.DatetimeIndex(["2018-02-16", "2018-02-20", "2018-02-23", "2019-07-12"])
    got = as_of(ev, weeks, ["ttm"])["ttm"].tolist()
    # Before the 10-K: no full year yet. On the filing date itself: still not usable.
    assert got[0] is None and got[1] is None
    assert got[2] == 70.0
    assert got[3] is None  # the last period ended more than 15 months earlier


def test_stock_events_latest_period_and_prior_year():
    rows = pd.DataFrame(
        {
            "period_start": ["2016-12-31", "2017-12-31", "2017-09-30"],
            "period_end": ["2016-12-31", "2017-12-31", "2017-09-30"],
            "filed": ["2017-02-20", "2018-02-20", "2017-11-01"],
            "value": [100.0, 130.0, 120.0],
        }
    )
    ev = stock_events(rows).set_index("filed")
    assert ev.loc["2017-11-01", "value"] == 120.0
    assert ev.loc["2018-02-20", "value"] == 130.0 and ev.loc["2018-02-20", "value_prev"] == 100.0


def test_split_factor_scales_share_counts_only_for_splits():
    days = pd.bdate_range("2020-01-01", periods=60)
    ratio = pd.Series(1.0, index=days)
    ratio.iloc[30:] = 0.25  # a 4:1 split: raw price drops to a quarter of the adjusted one
    ratio.iloc[:30] *= 1.02  # small dividend drift
    ref = np.array([days[5], days[40]], dtype="datetime64[ns]")
    at = pd.DatetimeIndex([days[50], days[50]])
    f = split_factor(ratio, ref, at)
    assert f[0] == pytest.approx(1.02 * 4) and f[1] == 1.0


def test_ff12_ranges():
    assert ff12(3571) == 6  # computers: business equipment
    assert ff12(7372) == 6  # software
    assert ff12(6022) == 11  # banks: money
    assert ff12(2834) == 10  # pharmaceuticals: healthcare
    assert ff12(2911) == 4  # petroleum refining: energy
    assert ff12(4911) == 8 and ff12(4950) == 12  # electric utilities; sanitary services is Other
    assert ff12(None) == 12 and ff12(float("nan")) == 12
    s = symbol_sectors(pd.DataFrame({"symbol": ["A", "B"], "sic": [3571, None]}), {"B": 11})
    assert s.to_dict() == {"A": 6, "B": 11}


def test_normalize_within_groups():
    x = pd.DataFrame([[1.0, 2.0, 3.0, 10.0, 20.0, 30.0]], columns=list("abcdef"))
    groups = pd.Series({"a": 1, "b": 1, "c": 1, "d": 2, "e": 2, "f": 2})
    z = normalize_within(x, None, groups, "zscore", clip=None, min_size=3)
    assert z.iloc[0].tolist() == pytest.approx([-1, 0, 1, -1, 0, 1])
    small = normalize_within(x, None, groups, "zscore", clip=None, min_size=4)
    assert small.isna().all().all()
