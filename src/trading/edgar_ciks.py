"""Map S&P 500 member tickers to SEC CIKs (Central Index Keys).

A CIK is the SEC's permanent ID for a filer. Tickers change and get reused; a
CIK doesn't, so it is the key for fundamentals. Order of precedence:

1. config.yaml `edgar.cik_overrides` (symbol -> CIK, or null for a member
   with no SEC filings, e.g. banks that filed with the FDIC).
2. The CIK Wikipedia lists for current members (stored in sp500_membership).
3. For removed members: the SEC's name list (cik-lookup-data.txt), names
   normalised (case, punctuation, Inc/Corp/Co, /DE/-style suffixes), keeping
   only candidates that filed a 10-K or 10-Q in a year the symbol was a
   member. Exactly one candidate -> matched; several -> "ambiguous" and none
   -> "unmatched" (both need an override).

`suspect_matches` lists matches whose SEC name shares few words with the
member's name, for a manual look.
"""

import re
from collections.abc import Callable

import pandas as pd

_STOP = (
    r"\b(INC|INCORPORATED|CORP|CORPORATION|CO|COMPANY|COMPANIES|LTD|LIMITED|PLC|LLC|"
    r"HOLDINGS?|GROUP|THE|NV|SA|LP|TRUST|INTERNATIONAL|INTL)\b"
)
MATCHES = ("override", "wikipedia", "name", "ambiguous", "unmatched", "none")


def normalize_name(name: str) -> str:
    s = re.sub(r"[/\\][A-Z]{2,3}[/\\]?", " ", str(name).upper())  # /DE/, \\DE\\, /NEW/ ...
    s = s.replace("'", "").replace("\u2019", "").replace(".", "")  # Kohl's, U.S.
    s = re.sub(r"[^A-Z0-9 ]", " ", s.replace("&", " AND "))
    return " ".join(re.sub(_STOP, " ", s).split())


def parse_cik_lookup(text: str) -> dict[str, set[int]]:
    """'NAME:0000320193:' lines -> normalised name -> CIKs."""
    out: dict[str, set[int]] = {}
    for line in text.splitlines():
        parts = line.rsplit(":", 2)
        if len(parts) == 3 and parts[1].isdigit():
            out.setdefault(normalize_name(parts[0]), set()).add(int(parts[1]))
    return out


def membership_years(
    periods: pd.DataFrame, first: int = 2016, last: int = 2026
) -> dict[str, set[int]]:
    """symbol -> calendar years (within [first, last]) in which it was a member."""
    out: dict[str, set[int]] = {}
    for sym, start, end in periods[["symbol", "start_date", "end_date"]].itertuples(index=False):
        lo = max(first, start.year if pd.notna(start) else first)
        hi = min(last, end.year if pd.notna(end) else last)
        out.setdefault(sym, set()).update(range(lo, hi + 1))
    return out


def resolve_ciks(
    members: pd.DataFrame,
    years: dict[str, set[int]],
    lookup: dict[str, set[int]],
    overrides: dict[str, int | None],
    filer_years: Callable[[int], set[int]],
) -> pd.DataFrame:
    """One row per member: symbol, name, cik (nullable), match, candidates.

    members: symbol, name, wiki_cik (nullable).
    years: membership years per symbol (see `membership_years`).
    filer_years: CIK -> years it filed a 10-K/10-Q (fetched from SEC submissions).
    """
    rows = []
    for sym, name, wiki in members[["symbol", "name", "wiki_cik"]].itertuples(index=False):
        if sym in overrides:
            cik = overrides[sym]
            rows.append((sym, name, cik, "override" if cik else "none", ""))
            continue
        if pd.notna(wiki):
            rows.append((sym, name, int(wiki), "wikipedia", ""))
            continue
        cands = sorted(lookup.get(normalize_name(name), set()))
        active = [c for c in cands if filer_years(c) & years.get(sym, set())]
        if len(active) == 1:
            rows.append((sym, name, active[0], "name", ""))
        else:
            match = "ambiguous" if active else "unmatched"
            rows.append((sym, name, None, match, ",".join(map(str, active or cands))))
    out = pd.DataFrame(rows, columns=["symbol", "name", "cik", "match", "candidates"])
    out["cik"] = out["cik"].astype("Int64")
    return out


def name_overlap(a: str, b: str) -> float:
    """Share of the shorter normalised name's words found in the other (0 to 1)."""
    wa, wb = set(normalize_name(a).split()), set(normalize_name(b).split())
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / min(len(wa), len(wb))


def suspect_matches(resolved: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    """Matched rows whose SEC name (column sec_name) shares few words with the member's name."""
    has = resolved["cik"].notna() & resolved["sec_name"].notna()
    r = resolved[has].copy()
    r["overlap"] = [name_overlap(a, b) for a, b in zip(r["name"], r["sec_name"], strict=True)]
    return r[r["overlap"] < threshold]
