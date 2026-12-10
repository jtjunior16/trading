"""Ticker -> CIK resolution."""

from datetime import date

import pandas as pd

from trading.edgar_ciks import (
    membership_years,
    name_overlap,
    normalize_name,
    parse_cik_lookup,
    resolve_ciks,
    suspect_matches,
)


def test_normalize_name():
    assert normalize_name("CELGENE CORP /DE/") == normalize_name("Celgene") == "CELGENE"
    assert normalize_name("Kohl's") == normalize_name("KOHLS Corp") == "KOHLS"
    assert normalize_name("US BANCORP \\DE\\") == normalize_name("U.S. Bancorp") == "US BANCORP"
    assert normalize_name("AT&T Inc.") == "AT AND T"


def test_parse_cik_lookup():
    text = (
        "APPLE INC:0000320193:\nCELGENE CORP /DE/:0000816284:\nCELGENE CORP:0000999999:\nbad line\n"
    )
    lk = parse_cik_lookup(text)
    assert lk["APPLE"] == {320193}
    assert lk["CELGENE"] == {816284, 999999}


def test_membership_years():
    periods = pd.DataFrame(
        {
            "symbol": ["A", "B", "B"],
            "start_date": [None, date(2018, 3, 1), date(2021, 6, 1)],
            "end_date": [date(2017, 5, 1), date(2019, 1, 2), None],
        }
    )
    y = membership_years(periods, first=2016, last=2022)
    assert y["A"] == {2016, 2017}
    assert y["B"] == {2018, 2019, 2021, 2022}


def test_resolve_precedence_and_filer_check():
    members = pd.DataFrame(
        {
            "symbol": ["OVR", "NONE", "WIKI", "NAME", "AMB", "OLD", "NOPE"],
            "name": ["Over", "Bank", "Wiki Co", "Celgene", "Twin", "Oldco", "Nobody"],
            "wiki_cik": [None, None, 111, None, None, None, None],
        }
    )
    years = {s: {2017, 2018} for s in members.symbol}
    lookup = {"CELGENE": {816284}, "TWIN": {1, 2}, "OLDCO": {7}, "OVER": {9}}
    filed = {816284: {2016, 2017, 2018}, 1: {2018}, 2: {2017}, 7: {2001, 2002}}
    res = resolve_ciks(
        members, years, lookup, {"OVR": 42, "NONE": None}, lambda c: filed.get(c, set())
    ).set_index("symbol")
    assert res.loc["OVR", ["cik", "match"]].tolist() == [42, "override"]
    assert pd.isna(res.loc["NONE", "cik"]) and res.loc["NONE", "match"] == "none"
    assert res.loc["WIKI", ["cik", "match"]].tolist() == [111, "wikipedia"]
    assert res.loc["NAME", ["cik", "match"]].tolist() == [816284, "name"]
    assert res.loc["AMB", "match"] == "ambiguous" and res.loc["AMB", "candidates"] == "1,2"
    # A name match that never filed while the symbol was a member doesn't count.
    assert res.loc["OLD", "match"] == "unmatched" and res.loc["OLD", "candidates"] == "7"
    assert res.loc["NOPE", "match"] == "unmatched"


def test_suspect_matches_flag_low_name_overlap():
    r = pd.DataFrame(
        {
            "symbol": ["GOOD", "BAD", "NONE"],
            "name": ["Celgene", "Yahoo!", "Bank"],
            "cik": pd.array([1, 2, None], dtype="Int64"),
            "sec_name": ["CELGENE CORP /DE/", "ALTABA INC.", None],
        }
    )
    assert suspect_matches(r)["symbol"].tolist() == ["BAD"]
    assert name_overlap("Celgene", "CELGENE CORP") == 1.0
    assert name_overlap("", "X") == 0.0
