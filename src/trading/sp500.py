"""S&P 500 membership history, rebuilt from Wikipedia.

Two pages, fetched as raw wikitext:
- "List of S&P 500 companies": today's members, with GICS sector, sub-industry,
  date added and CIK.
- "Historical components of the S&P 500": dated changes ("A replaced B").

Membership periods are rebuilt by starting from today's members and undoing each
change, newest first. A period is [start_date, end_date): start_date is the
effective date the symbol was added (None = before the first recorded change),
end_date is the effective date it was removed (None = still a member). On an
effective date the added symbol is a member and the removed one is not.

Tickers are as Wikipedia records them at the time of each change. Wikipedia does
not record renames as index changes, so a member added under an old ticker and
renamed later shows up as an anomaly unless mapped in config.yaml
(`sp500.ticker_renames`, passed in as `renames`).
"""

import html
import re
import ssl
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime

import certifi
import pandas as pd

CURRENT_PAGE = "List of S&P 500 companies"
CHANGES_PAGE = "Historical components of the S&P 500"
USER_AGENT = "trading-research-script/0.1 (personal research)"


@dataclass(frozen=True)
class Change:
    effective_date: date
    added_ticker: str | None
    added_name: str | None
    removed_ticker: str | None
    removed_name: str | None
    reason: str | None


@dataclass(frozen=True)
class Member:
    symbol: str
    name: str
    sector: str | None
    sub_industry: str | None
    date_added: date | None
    cik: str | None


# ------------------------------------------------------------------- fetching


def fetch_wikitext(title: str) -> str:
    url = "https://en.wikipedia.org/w/index.php?" + urllib.parse.urlencode(
        {"title": title, "action": "raw"}
    )
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    # Verify against certifi's CA bundle: Python's default context on Windows also
    # loads the OS store, whose expired roots can break Wikipedia's chain.
    ctx = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(req, timeout=60, context=ctx) as r:
        return r.read().decode("utf-8")


# -------------------------------------------------------------------- parsing


def clean(cell: str) -> str:
    """Wiki markup to plain text: links, symbol templates, bold/italic, entities."""
    # Exchange ticker templates: {{NyseSymbol|MMM}}, {{NasdaqSymbol|X}}, {{BZX link|CBOE}} ...
    s = re.sub(r"\{\{[\w ]*(?:symbol|link)\|([^}|]+)[^}]*\}\}", r"\1", cell, flags=re.I)
    s = re.sub(r"\{\{[^{}]*\}\}", "", s)
    s = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", s)
    s = s.replace("'''", "").replace("''", "")
    s = re.sub(r"<[^>]+>", "", s)
    return html.unescape(s).strip()


def parse_date(text: str) -> date | None:
    text = clean(text).replace("Sept.", "September").replace(".", "")
    for fmt in ("%B %d, %Y", "%b %d, %Y", "%Y-%m-%d", "%d %B %Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def _table(wikitext: str, table_id: str) -> str:
    start = wikitext.index(f'id="{table_id}"')
    end = wikitext.index("\n|}", start)
    t = wikitext[start:end]
    t = re.sub(r"<!--.*?-->", "", t, flags=re.S)
    t = re.sub(r"<ref[^>]*/>", "", t)
    return re.sub(r"<ref[^>]*>.*?</ref>", "", t, flags=re.S)


def _rows(table: str) -> list[list[str]]:
    """Data rows as lists of raw cells. Header rows (starting with '!') are skipped."""
    rows = []
    for chunk in table.split("\n|-")[1:]:
        body = chunk.strip("\n")
        if not body or body.startswith("!"):
            continue
        cells = re.split(r"\n\|\|?|\|\|", "\n" + body)[1:]
        rows.append([c.strip() for c in cells])
    return rows


def _ticker(cell: str) -> str | None:
    t = clean(cell).strip("| ").upper()
    return t or None


def parse_changes(wikitext: str) -> tuple[list[Change], list[str]]:
    """Rows of the changes table, plus warnings for rows that couldn't be parsed."""
    changes, warnings = [], []
    for cells in _rows(_table(wikitext, "changes")):
        if len(cells) < 6:
            warnings.append(f"changes row with {len(cells)} cells skipped: {cells}")
            continue
        d = parse_date(cells[0])
        if d is None:
            warnings.append(f"unparseable date {cells[0]!r} in changes row: {cells[:5]}")
            continue
        added, removed = _ticker(cells[1]), _ticker(cells[3])
        if not added and not removed:
            warnings.append(f"changes row with no tickers skipped: {cells[:6]}")
            continue
        changes.append(
            Change(
                effective_date=d,
                added_ticker=added,
                added_name=clean(cells[2]) or None,
                removed_ticker=removed,
                removed_name=clean(cells[4]) or None,
                reason=clean(cells[5]) or None,
            )
        )
    return changes, warnings


def parse_current(wikitext: str) -> list[Member]:
    members = []
    for cells in _rows(_table(wikitext, "constituents")):
        if len(cells) < 7:
            continue
        members.append(
            Member(
                symbol=_ticker(cells[0]),
                name=clean(cells[1]),
                sector=clean(cells[2]) or None,
                sub_industry=clean(cells[3]) or None,
                date_added=parse_date(cells[5]),
                cik=clean(cells[6]) or None,
            )
        )
    return members


# ---------------------------------------------------------- membership rebuild


def build_membership(
    current: list[Member],
    changes: list[Change],
    renames: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Membership periods (symbol, start_date, end_date, name) and anomalies.

    Changes are undone newest first. Changes on the same date are applied
    together: all of that date's additions are undone before its removals,
    so a symbol removed and re-added on one date doesn't trip the checks.
    """
    renames = renames or {}
    open_end: dict[str, date | None] = {m.symbol: None for m in current}
    names = {m.symbol: m.name for m in current}
    periods: list[tuple[str, date | None, date | None, str | None]] = []
    anomalies: list[str] = []

    by_date: dict[date, list[Change]] = {}
    for c in changes:
        by_date.setdefault(c.effective_date, []).append(c)

    for d in sorted(by_date, reverse=True):
        for c in by_date[d]:
            if not c.added_ticker:
                continue
            sym = renames.get(c.added_ticker, c.added_ticker)
            if sym in open_end:
                periods.append((sym, d, open_end.pop(sym), names.get(sym) or c.added_name))
            else:
                anomalies.append(f"{d}: {c.added_ticker} added but not a member afterwards")
        for c in by_date[d]:
            if not c.removed_ticker:
                continue
            sym = c.removed_ticker
            if sym in open_end:
                anomalies.append(f"{d}: {sym} removed but already a member before")
                continue
            open_end[sym] = d
            names.setdefault(sym, c.removed_name)

    for sym, end in open_end.items():
        periods.append((sym, None, end, names.get(sym)))

    df = pd.DataFrame(periods, columns=["symbol", "start_date", "end_date", "name"])
    return df.sort_values(["symbol", "start_date"], na_position="first", ignore_index=True), (
        anomalies
    )


def members_on(periods: pd.DataFrame, day: date) -> set[str]:
    start_ok = periods["start_date"].isna() | (periods["start_date"] <= day)
    end_ok = periods["end_date"].isna() | (periods["end_date"] > day)
    return set(periods.loc[start_ok & end_ok, "symbol"])


def membership_mask(periods: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Boolean table (dates x symbols): True where the symbol was a member that day.

    This is the shape `run_backtest(tradable=...)` expects.
    """
    symbols = sorted(periods["symbol"].unique())
    mask = pd.DataFrame(False, index=dates, columns=symbols)
    days = dates.date if isinstance(dates, pd.DatetimeIndex) else dates
    for sym, start, end in periods[["symbol", "start_date", "end_date"]].itertuples(index=False):
        ok = pd.Series(True, index=dates)
        if pd.notna(start):
            ok &= days >= start
        if pd.notna(end):
            ok &= days < end
        mask[sym] |= ok.to_numpy()
    return mask
