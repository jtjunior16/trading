"""SEC client (rate limit, cache) and the point-in-time company-facts parser."""

import gzip
from datetime import date

import pytest

from trading.edgar import (
    RateLimiter,
    SecClient,
    company_profile,
    filer_years,
    parse_company_facts,
)

ITEMS = {
    "revenue": [
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "SalesRevenueNet",
    ],
    "assets": ["Assets"],
    "shares": ["dei:EntityCommonStockSharesOutstanding"],
}


def fact(val, end, filed, form="10-K", start=None, accn="a1"):
    v = {"val": val, "end": end, "filed": filed, "form": form, "accn": accn}
    if start:
        v["start"] = start
    return v


def facts(usgaap=None, dei=None):
    return {"facts": {"us-gaap": usgaap or {}, "dei": dei or {}}}


def node(*vals, unit="USD"):
    return {"units": {unit: list(vals)}}


def test_fields_combine_across_years():
    """Revenue moves from SalesRevenueNet to RevenueFromContract... (the 2018 ASC 606 change)."""
    f = facts(
        {
            "SalesRevenueNet": node(fact(100, "2016-12-31", "2017-02-20", start="2016-01-01")),
            "RevenueFromContractWithCustomerExcludingAssessedTax": node(
                fact(120, "2018-12-31", "2019-02-20", start="2018-01-01")
            ),
        }
    )
    df = parse_company_facts(f, ITEMS)
    rev = df[df["item"] == "revenue"].set_index("period_end")
    assert rev.loc[date(2016, 12, 31), "value"] == 100
    assert (
        rev.loc[date(2018, 12, 31), "tag"] == "RevenueFromContractWithCustomerExcludingAssessedTax"
    )


def test_first_filed_value_wins_over_later_revisions():
    f = facts(
        {
            "Revenues": node(
                fact(100, "2017-12-31", "2018-02-20", start="2017-01-01", accn="orig"),
                fact(95, "2017-12-31", "2019-02-20", start="2017-01-01", accn="rev"),  # restated
            )
        }
    )
    df = parse_company_facts(f, ITEMS)
    assert df["value"].tolist() == [100] and df["filed"].tolist() == [date(2018, 2, 20)]


def test_within_one_filing_the_higher_priority_field_wins():
    f = facts(
        {
            "SalesRevenueNet": node(fact(99, "2017-12-31", "2018-02-20", start="2017-01-01")),
            "Revenues": node(fact(100, "2017-12-31", "2018-02-20", start="2017-01-01")),
        }
    )
    df = parse_company_facts(f, ITEMS)
    assert df["tag"].tolist() == ["Revenues"]


def test_amendments_other_forms_and_units_are_dropped():
    f = facts(
        {
            "Assets": {
                "units": {
                    "USD": [
                        fact(10, "2017-12-31", "2018-02-20", form="10-K/A"),
                        fact(11, "2017-12-31", "2018-01-05", form="8-K"),
                        fact(12, "2017-12-31", "2018-02-21", form="10-K"),
                    ],
                    "EUR": [fact(9, "2017-12-31", "2018-02-01")],
                }
            }
        }
    )
    df = parse_company_facts(f, ITEMS)
    assert df["value"].tolist() == [12]


def test_instants_have_start_equal_to_end():
    df = parse_company_facts(facts({"Assets": node(fact(10, "2017-12-31", "2018-02-20"))}), ITEMS)
    assert df["period_start"].iloc[0] == df["period_end"].iloc[0] == date(2017, 12, 31)


def test_share_classes_in_one_filing_are_summed():
    dei = {
        "EntityCommonStockSharesOutstanding": node(
            fact(300, "2018-01-31", "2018-02-20", accn="x"),  # class A
            fact(50, "2018-01-31", "2018-02-20", accn="x"),  # class B
            unit="shares",
        )
    }
    df = parse_company_facts(facts(dei=dei), ITEMS)
    assert df["value"].tolist() == [350]
    assert df["unit"].tolist() == ["shares"]


def test_empty_facts_give_an_empty_frame():
    df = parse_company_facts(facts(), ITEMS)
    assert df.empty and "value" in df.columns


def test_filer_years_and_profile():
    subs = {
        "name": "ACME CORP",
        "sic": "3571",
        "sicDescription": "Electronic Computers",
        "tickers": ["ACME", "ACME-P"],
        "filings": {
            "recent": {
                "filingDate": ["2024-02-01", "2023-05-01", "2023-01-10"],
                "form": ["10-K", "10-Q", "8-K"],
            },
            "files": [{"filingFrom": "2008-01-01", "filingTo": "2010-12-31"}],
        },
    }
    assert filer_years(subs) == {2008, 2009, 2010, 2023, 2024}
    assert filer_years(None) == set()
    p = company_profile(subs)
    assert p == {
        "sec_name": "ACME CORP",
        "sic": 3571,
        "sic_description": "Electronic Computers",
        "sec_tickers": "ACME,ACME-P",
    }
    assert company_profile({})["sic"] is None


def test_rate_limiter_spaces_calls():
    now = [0.0]
    slept = []

    def sleep(s):
        slept.append(s)
        now[0] += s

    rl = RateLimiter(0.1, clock=lambda: now[0], sleep=sleep)
    rl.wait()
    rl.wait()
    now[0] += 0.5
    rl.wait()
    assert slept == [pytest.approx(0.1)]


def test_client_caches_gzip_and_remembers_missing(tmp_path, monkeypatch):
    calls = []

    def fake_fetch(self, url):
        calls.append(url)
        return None if "missing" in url else b'{"ok": 1}'

    monkeypatch.setattr(SecClient, "_fetch", fake_fetch)
    c = SecClient(user_agent="test-agent", cache_dir=tmp_path)
    assert c.get("https://x/a", "a.json") == b'{"ok": 1}'
    assert c.get("https://x/a", "a.json") == b'{"ok": 1}'
    assert gzip.decompress((tmp_path / "a.json.gz").read_bytes()) == b'{"ok": 1}'
    assert c.get("https://x/missing", "m.json") is None
    assert c.get("https://x/missing", "m.json") is None
    assert calls == ["https://x/a", "https://x/missing"]
    SecClient(user_agent="test-agent", cache_dir=tmp_path, refresh=True).get(
        "https://x/a", "a.json"
    )
    assert calls[-1] == "https://x/a"


def test_client_needs_a_user_agent(monkeypatch):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    with pytest.raises(RuntimeError, match="SEC_USER_AGENT"):
        SecClient()
