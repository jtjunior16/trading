"""Parser and membership-rebuild tests on small hand-written wikitext."""

from datetime import date

import pandas as pd

from trading.load_sp500 import load_renames
from trading.sp500 import (
    Change,
    Member,
    build_membership,
    clean,
    members_on,
    membership_mask,
    parse_changes,
    parse_current,
    parse_date,
)

CURRENT = """intro
{| class="wikitable sortable" id="constituents"
|-
![[Ticker symbol|Symbol]]
! Security !! GICS Sector !! GICS Sub-Industry !! HQ !! Date added !! CIK !! Founded
|-
|| {{NyseSymbol|MMM}}
|| [[3M]]
|| Industrials
|| Industrial Conglomerates
|| [[Saint Paul, Minnesota]]
|| 1957-03-04
|| 0000066740
|| 1902
|-
|| {{NyseSymbol|BRK.B}} <!-- DO NOT CHANGE THIS TICKER -->
|| [[Berkshire Hathaway]]
|| Financials
|| Multi-Sector Holdings
|| [[Omaha, Nebraska]]
|| 2010-02-16
|| 0001067983
|| 1839
|-
|| {{BZX link|CBOE}}
|| [[Cboe Global Markets]]
|| Financials
|| Financial Exchanges & Data
|| [[Chicago]], Illinois
|| 2017-03-01
|| 0001374310
|| 1973
|}
"""

CHANGES = """intro
{| class="wikitable sortable" id="changes"
|-
! data-sort-type="date" rowspan="2" | Effective Date
! colspan="2" | Added
! colspan="2" | Removed
! rowspan="2" | Reason
! rowspan="2" | Refs
|-
! Ticker || Security || Ticker || Security
|-
|March 1, 2017
|CBOE
|[[Cboe Global Markets|Cboe Holdings]]
|OLDX
|[[Old Example Inc.]]
|Market capitalization changes.
|<ref>{{cite web |url=https://example.com |title=multi
line ref}}</ref>
|-
|| March 20, 2019
||
||
|| TFCF
|| [[21st Century Fox]]
|| Ticker change; '''removed'''.
|| <ref name=":1" />
|-
|| December 2, 2013
|| ALLE |
|| [[Allegion]]
|| JCP |
|| [[JCPenney]]
|| Spin-off.
|-
| November 1, 2016
| ARNC
| [[Arconic]]
| AA
| [[Alcoa]]
| Spin-off &amp; rename.
|-
|| not a date
|| XX
|| [[X]]
||
||
|| bad row
||
|}
"""


def test_clean_markup():
    assert clean("[[Cboe Global Markets|Cboe Holdings]]") == "Cboe Holdings"
    assert clean("{{NasdaqSymbol|AAPL}}") == "AAPL"
    assert clean("{{BZX link|CBOE}}") == "CBOE"
    assert clean("'''bold''' &amp; [[link]]") == "bold & link"


def test_parse_date_formats():
    assert parse_date("March 1, 2017 ") == date(2017, 3, 1)
    assert parse_date("Sept. 5, 2019") == date(2019, 9, 5)
    assert parse_date("2017-03-01") == date(2017, 3, 1)
    assert parse_date("soon") is None


def test_parse_current():
    members = parse_current(CURRENT)
    assert [m.symbol for m in members] == ["MMM", "BRK.B", "CBOE"]
    m = members[0]
    assert (m.name, m.sector, m.date_added, m.cik) == (
        "3M",
        "Industrials",
        date(1957, 3, 4),
        "0000066740",
    )


def test_parse_changes_handles_format_variants():
    changes, warnings = parse_changes(CHANGES)
    assert [(c.effective_date, c.added_ticker, c.removed_ticker) for c in changes] == [
        (date(2017, 3, 1), "CBOE", "OLDX"),
        (date(2019, 3, 20), None, "TFCF"),
        (date(2013, 12, 2), "ALLE", "JCP"),  # stray trailing "|" stripped
        (date(2016, 11, 1), "ARNC", "AA"),
    ]
    assert changes[0].added_name == "Cboe Holdings"
    assert changes[1].reason == "Ticker change; removed."
    assert changes[3].reason == "Spin-off & rename."
    assert len(warnings) == 1 and "not a date" in warnings[0]


def m(symbol):
    return Member(symbol, symbol, None, None, None, None)


def c(d, added=None, removed=None):
    return Change(d, added, None, removed, None, None)


def test_build_membership_undoes_changes_backwards():
    current = [m("A"), m("NEW")]
    changes = [c(date(2020, 6, 1), added="NEW", removed="OLD")]
    periods, anomalies = build_membership(current, changes)
    assert anomalies == []
    assert members_on(periods, date(2020, 5, 29)) == {"A", "OLD"}
    assert members_on(periods, date(2020, 6, 1)) == {"A", "NEW"}  # effective date: new is in
    row = periods.set_index("symbol").loc["OLD"]
    assert pd.isna(row["start_date"]) and row["end_date"] == date(2020, 6, 1)


def test_rejoining_member_gets_two_periods():
    current = [m("A")]
    changes = [
        c(date(2018, 1, 2), removed="A", added="B"),
        c(date(2021, 1, 4), removed="B", added="A"),
    ]
    periods, anomalies = build_membership(current, changes)
    assert anomalies == []
    a = periods[periods.symbol == "A"]
    assert len(a) == 2
    assert members_on(periods, date(2019, 6, 3)) == {"B"}
    assert members_on(periods, date(2017, 6, 1)) == {"A"}


def test_same_day_add_and_remove_of_one_symbol():
    current = [m("A")]
    changes = [c(date(2020, 1, 2), added="A"), c(date(2020, 1, 2), removed="A")]
    _, anomalies = build_membership(current, changes)
    assert anomalies == []


def test_rename_mapping_and_anomalies():
    current = [m("META")]
    changes = [c(date(2013, 12, 23), added="FB", removed="X")]
    _, anomalies = build_membership(current, changes)
    assert anomalies == ["2013-12-23: FB added but not a member afterwards"]
    periods, anomalies = build_membership(current, changes, {"FB": "META"})
    assert anomalies == []
    assert members_on(periods, date(2013, 12, 20)) == {"X"}
    assert members_on(periods, date(2013, 12, 23)) == {"META"}


def test_membership_mask():
    current = [m("NEW")]
    periods, _ = build_membership(current, [c(date(2020, 1, 3), added="NEW", removed="OLD")])
    dates = pd.bdate_range("2020-01-01", "2020-01-06")
    mask = membership_mask(periods, dates)
    assert mask["OLD"].tolist() == [True, True, False, False]
    assert mask["NEW"].tolist() == [False, False, True, True]


def test_project_renames_load_uppercased():
    renames = load_renames()
    assert renames["FB"] == "META"
    assert all(k == k.upper() and v == v.upper() for k, v in renames.items())
