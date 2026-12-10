"""SEC EDGAR: a polite client and a point-in-time parser for XBRL company facts.

The SEC asks automated clients to send a User-Agent with a contact and to stay
under 10 requests a second. The contact comes from the SEC_USER_AGENT
environment variable (set in .env, quoted); it is never written in code or
config. Responses are cached gzip-compressed under data/raw/edgar/
(gitignored), so a rerun doesn't refetch unless asked to.

Company facts (data.sec.gov/api/xbrl/companyfacts/CIK##########.json) hold
every XBRL value a company has filed: for each field name ("tag", e.g.
us-gaap:Revenues) and unit, a list of values with the period they cover
(start/end; no start for balance-sheet instants), the form (10-Q, 10-K ...),
the filing date and the accession number. Each filing repeats earlier periods,
sometimes revised. `parse_company_facts` turns that into one value per item and
period: the FIRST one filed, so a backtest only sees what was public then.
"""

import gzip
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

from trading.config import ROOT, require_env

CACHE_DIR = ROOT / "data" / "raw" / "edgar"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
LOOKUP_URL = "https://www.sec.gov/Archives/edgar/cik-lookup-data.txt"
FORMS = ("10-Q", "10-K", "10-KT")  # originals only: amendments (10-K/A) are later revisions
SHARE_UNITS = ("shares",)
MONEY_UNITS = ("USD",)
FACT_COLUMNS = [
    "item",
    "tag",
    "unit",
    "period_start",
    "period_end",
    "form",
    "filed",
    "accn",
    "value",
]


class RateLimiter:
    """At most one call per `interval` seconds."""

    def __init__(self, interval: float = 0.11, clock=time.monotonic, sleep=time.sleep):
        self.interval, self.clock, self.sleep = interval, clock, sleep
        self.last = -float("inf")

    def wait(self) -> None:
        gap = self.clock() - self.last
        if gap < self.interval:
            self.sleep(self.interval - gap)
        self.last = self.clock()


class SecClient:
    """Fetch SEC files with a contact User-Agent, a rate limit, retries and a gzip cache."""

    def __init__(
        self,
        user_agent: str | None = None,
        cache_dir: Path = CACHE_DIR,
        refresh: bool = False,
        limiter: RateLimiter | None = None,
        retries: int = 4,
    ):
        self.user_agent = user_agent or require_env("SEC_USER_AGENT")
        self.cache_dir = Path(cache_dir)
        self.refresh = refresh
        self.limiter = limiter or RateLimiter()
        self.retries = retries
        self.requests = 0

    def _fetch(self, url: str) -> bytes | None:
        """Raw bytes, or None for a 404 (e.g. a CIK with no XBRL facts)."""
        headers = {"User-Agent": self.user_agent, "Accept-Encoding": "gzip"}
        for attempt in range(self.retries + 1):
            self.limiter.wait()
            self.requests += 1
            try:
                with urllib.request.urlopen(
                    urllib.request.Request(url, headers=headers), timeout=120
                ) as r:
                    body = r.read()
                    if r.headers.get("Content-Encoding") == "gzip":
                        body = gzip.decompress(body)
                    return body
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return None
                if e.code not in (429, 500, 502, 503, 504) or attempt == self.retries:
                    raise
            except (urllib.error.URLError, TimeoutError):
                if attempt == self.retries:
                    raise
            time.sleep(2**attempt)  # back off: 1, 2, 4, 8 s
        return None

    def get(self, url: str, cache_name: str) -> bytes | None:
        """Bytes from the cache, or fetched and cached. None if the SEC has no such file."""
        path = self.cache_dir / (cache_name + ".gz")
        missing = self.cache_dir / (cache_name + ".missing")
        if not self.refresh:
            if path.exists():
                return gzip.decompress(path.read_bytes())
            if missing.exists():
                return None
        body = self._fetch(url)
        path.parent.mkdir(parents=True, exist_ok=True)
        if body is None:
            missing.touch()
            return None
        path.write_bytes(gzip.compress(body))
        missing.unlink(missing_ok=True)
        return body

    def company_facts(self, cik: int) -> dict | None:
        body = self.get(FACTS_URL.format(cik=cik), f"companyfacts/CIK{cik:010d}.json")
        return json.loads(body) if body else None

    def submissions(self, cik: int) -> dict | None:
        body = self.get(SUBMISSIONS_URL.format(cik=cik), f"submissions/CIK{cik:010d}.json")
        return json.loads(body) if body else None

    def cik_lookup_text(self) -> str:
        body = self.get(LOOKUP_URL, "cik-lookup-data.txt")
        if body is None:
            raise RuntimeError("SEC cik-lookup-data.txt not found")
        return body.decode("latin-1")


# ----------------------------------------------------------------- submissions


def filer_years(submissions: dict | None) -> set[int]:
    """Calendar years in which the company filed a 10-K, 10-Q or 10-KT."""
    if not submissions:
        return set()
    filings = submissions.get("filings", {})
    recent = filings.get("recent", {})
    years = {
        int(d[:4])
        for d, form in zip(recent.get("filingDate", []), recent.get("form", []), strict=False)
        if form in FORMS
    }
    # Older filings sit in extra files; their range is enough to know the company filed then.
    for extra in filings.get("files", []):
        years |= set(range(int(extra["filingFrom"][:4]), int(extra["filingTo"][:4]) + 1))
    return years


def company_profile(submissions: dict | None) -> dict:
    """SEC name, SIC code and description, and current tickers."""
    s = submissions or {}
    sic = s.get("sic")
    return {
        "sec_name": s.get("name"),
        "sic": int(sic) if sic and str(sic).isdigit() else None,
        "sic_description": s.get("sicDescription") or None,
        "sec_tickers": ",".join(s.get("tickers", [])) or None,
    }


# --------------------------------------------------------------- company facts


def _tag_values(facts: dict, tag: str) -> list[tuple[str, dict]]:
    """[(unit, value dict)] for 'Revenues' (us-gaap) or 'dei:EntityCommonStockSharesOutstanding'."""
    ns, _, name = tag.rpartition(":")
    node = facts.get("facts", {}).get(ns or "us-gaap", {}).get(name)
    if not node:
        return []
    return [(unit, v) for unit, vals in node.get("units", {}).items() for v in vals]


def parse_company_facts(facts: dict, items: dict[str, list[str]]) -> pd.DataFrame:
    """One row per (item, period): the first-filed value, from the item's tags in priority order.

    items: item name -> tags in priority order. Only original 10-Q/10-K/10-KT
    values in USD (or shares, for share counts) are kept. For each item and
    period (start, end) the earliest filing wins; within one filing, the
    higher-priority tag. Instants (no start) get period_start = period_end.
    A share count reported per share class in one filing (same tag, end and
    accession) is summed across classes.
    """
    rows = []
    for item, tags in items.items():
        for priority, tag in enumerate(tags):
            for unit, v in _tag_values(facts, tag):
                if v.get("form") not in FORMS or "filed" not in v or "end" not in v:
                    continue
                if unit not in MONEY_UNITS + SHARE_UNITS:
                    continue
                rows.append(
                    {
                        "item": item,
                        "priority": priority,
                        "tag": tag,
                        "unit": unit,
                        "period_start": v.get("start", v["end"]),
                        "period_end": v["end"],
                        "form": v["form"],
                        "filed": v["filed"],
                        "accn": v.get("accn"),
                        "value": float(v["val"]),
                    }
                )
    if not rows:
        return pd.DataFrame(columns=FACT_COLUMNS)
    df = pd.DataFrame(rows)
    shares = df["unit"].isin(SHARE_UNITS)
    if shares.any():
        keys = [
            "item",
            "priority",
            "tag",
            "unit",
            "period_start",
            "period_end",
            "form",
            "filed",
            "accn",
        ]
        summed = (
            df[shares].drop_duplicates().groupby(keys, as_index=False, dropna=False)["value"].sum()
        )
        df = pd.concat([df[~shares], summed], ignore_index=True)
    df = df.sort_values(["item", "period_start", "period_end", "filed", "priority"])
    first = df.drop_duplicates(["item", "period_start", "period_end"], keep="first")
    out = first[FACT_COLUMNS].copy()
    for col in ("period_start", "period_end", "filed"):
        out[col] = pd.to_datetime(out[col]).dt.date
    return out.reset_index(drop=True)
