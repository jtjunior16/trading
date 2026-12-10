"""Point-in-time weekly fundamentals from the `fundamentals` table (trading.load_fundamentals).

On each signal date t a stock sees only values filed at least one day before t
(`filed < t`): a filing that lands after Friday's close can't be traded on.
Values whose period ended more than 15 months before t count as missing.

Flows (revenue, gross profit, operating income, net income, operating cash
flow) are trailing-twelve-month (TTM) sums:
- Quarters come straight from 3-month values where filed, otherwise from
  year-to-date differences within a fiscal year: Q2 = 6M - Q1, Q3 = 9M - 6M,
  Q4 = annual - 9M (cash flow is usually reported only year to date). A derived
  quarter becomes known when the later of its two filings is filed.
- TTM = the sum of the last four consecutive quarters known at the time, or the
  latest annual value if that ends later. TTM a year earlier (quarters 5-8) and
  the latest quarter and the same quarter a year earlier are kept for growth
  and earnings-change features.

Balance-sheet items (assets, liabilities, equity, shares) take the value with
the latest period end among those filed, plus the value about a year before it.

Market cap = shares x the raw (unadjusted) close on t. Share counts are as of
their own date, so a split between that date and t is applied: the ratio of
raw to adjusted price jumps at a split (adjusted prices are back-adjusted).
Changes within [0.7, 1.45] are treated as dividends and ignored; a spin-off can
also move the ratio, and that error lasts until the next filing.
"""

from collections.abc import Iterable

import numpy as np
import pandas as pd
import sqlalchemy as sa

FLOW_ITEMS = ("revenue", "gross_profit", "operating_income", "net_income", "op_cash_flow")
STOCK_ITEMS = ("assets", "liabilities", "equity", "shares")
QUARTER_DAYS = (75, 105)
YEAR_DAYS = (340, 390)
STALE_DAYS = 456  # about 15 months
SPLIT_IGNORE = (0.7, 1.45)


def _as_days(values) -> np.ndarray:
    """Dates -> integer days since 1970 (NaT -> a very negative number)."""
    d = pd.to_datetime(pd.Series(values)).to_numpy(dtype="datetime64[D]")
    return d.astype("int64")


def _from_days(days) -> pd.Series:
    return pd.to_datetime(np.asarray(days, dtype="int64"), unit="D")


def _arrays(rows: pd.DataFrame):
    return (
        _as_days(rows["period_start"]),
        _as_days(rows["period_end"]),
        _as_days(rows["filed"]),
        rows["value"].to_numpy(dtype=float),
    )


def _quarter_list(start, end, filed, value) -> list[tuple[int, float, int]]:
    """[(end, value, filed)] quarters: direct 3-month values, else year-to-date differences."""
    lo, hi = QUARTER_DAYS
    dur = end - start
    best: dict[int, tuple[int, float, int]] = {}  # end -> (rank, value, filed)
    for i in np.flatnonzero((dur >= lo) & (dur <= hi)):
        e, f = int(end[i]), int(filed[i])
        cur = best.get(e)
        if cur is None or (0, f) < (cur[0], cur[2]):
            best[e] = (0, float(value[i]), f)
    ytd = np.flatnonzero(dur >= lo)
    by_start: dict[int, list[int]] = {}
    for i in ytd:
        by_start.setdefault(int(start[i]), []).append(i)
    for idx in by_start.values():
        idx.sort(key=lambda i: end[i])
        for a, b in zip(idx, idx[1:], strict=False):
            gap = end[b] - end[a]
            if lo <= gap <= hi:
                e, f = int(end[b]), int(max(filed[a], filed[b]))
                cur = best.get(e)
                if cur is None or (1, f) < (cur[0], cur[2]):
                    best[e] = (1, float(value[b] - value[a]), f)
    # Q4 from the annual minus three known quarters, when no 9-month value was filed.
    y_lo, y_hi = YEAR_DAYS
    for i in np.flatnonzero((dur >= y_lo) & (dur <= y_hi)):
        s, e = int(start[i]), int(end[i])
        if e in best:
            continue
        inside = sorted(k for k in best if s < k < e)
        if len(inside) != 3 or not lo <= e - inside[-1] <= hi:
            continue
        if not all(lo <= b - a <= hi for a, b in zip(inside, inside[1:], strict=False)):
            continue
        f = int(max([filed[i], *(best[k][2] for k in inside)]))
        best[e] = (2, float(value[i] - sum(best[k][1] for k in inside)), f)
    return sorted((e, v, f) for e, (_, v, f) in best.items())


def quarters(rows: pd.DataFrame) -> pd.DataFrame:
    """One flow item for one company -> quarterly values (end, value, filed).

    rows: period_start, period_end, filed, value (any date-like types).
    Direct 3-month values win over derived ones for the same quarter end.
    """
    if rows.empty:
        return pd.DataFrame(columns=["end", "value", "filed"])
    q = _quarter_list(*_arrays(rows))
    return pd.DataFrame(
        {
            "end": _from_days([e for e, _, _ in q]),
            "value": [v for _, v, _ in q],
            "filed": _from_days([f for _, _, f in q]),
        }
    )


def _consecutive(ends: list[int], n: int) -> bool:
    if len(ends) < n:
        return False
    tail = ends[-n:]
    return all(
        QUARTER_DAYS[0] <= b - a <= QUARTER_DAYS[1] for a, b in zip(tail, tail[1:], strict=False)
    )


def flow_events(rows: pd.DataFrame) -> pd.DataFrame:
    """As-of TTM values for one flow item of one company, one row per filing date.

    Columns: filed, end, ttm, ttm_prev, q_last, q_yago.
    """
    cols = ["filed", "end", "ttm", "ttm_prev", "q_last", "q_yago"]
    if rows.empty:
        return pd.DataFrame(columns=cols)
    start, end, filed, value = _arrays(rows)
    q = _quarter_list(start, end, filed, value)
    dur = end - start
    ann_idx = np.flatnonzero((dur >= YEAR_DAYS[0]) & (dur <= YEAR_DAYS[1]))
    annual = sorted((int(filed[i]), int(end[i]), float(value[i])) for i in ann_idx)
    q_by_filed = sorted((f, e, v) for e, v, f in q)
    dates = sorted({f for f, _, _ in q_by_filed} | {f for f, _, _ in annual})
    known_q: dict[int, float] = {}
    known_a: dict[int, float] = {}
    qi = ai = 0
    out = []
    for d in dates:
        while qi < len(q_by_filed) and q_by_filed[qi][0] <= d:
            _, e, v = q_by_filed[qi]
            known_q.setdefault(e, v)
            qi += 1
        while ai < len(annual) and annual[ai][0] <= d:
            _, e, v = annual[ai]
            known_a.setdefault(e, v)
            ai += 1
        ends = sorted(known_q)
        vals = [known_q[e] for e in ends]
        row_end, ttm, ttm_prev, q_last, q_yago = None, np.nan, np.nan, np.nan, np.nan
        if _consecutive(ends, 4):
            row_end, ttm = ends[-1], sum(vals[-4:])
            if _consecutive(ends, 8):
                ttm_prev = sum(vals[-8:-4])
        if ends:
            q_last = vals[-1]
            if _consecutive(ends, 5):
                q_yago = vals[-5]
        if known_a:
            ea = max(known_a)
            if row_end is None or ea > row_end:
                prev = [e for e in known_a if YEAR_DAYS[0] <= ea - e <= YEAR_DAYS[1]]
                row_end, ttm = ea, known_a[ea]
                ttm_prev = known_a[max(prev)] if prev else np.nan
        if row_end is not None:
            out.append((d, row_end, ttm, ttm_prev, q_last, q_yago))
    if not out:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(out, columns=cols)
    df["filed"] = _from_days(df["filed"])
    df["end"] = _from_days(df["end"])
    return df


def stock_events(rows: pd.DataFrame) -> pd.DataFrame:
    """As-of balance-sheet values for one item of one company, one row per filing date.

    Columns: filed, end, value, end_prev, value_prev (about a year before `end`).
    """
    cols = ["filed", "end", "value", "end_prev", "value_prev"]
    if rows.empty:
        return pd.DataFrame(columns=cols)
    _, end, filed, value = _arrays(rows)
    order = np.lexsort((end, filed))
    known: dict[int, float] = {}
    out = []
    i = 0
    n = len(order)
    while i < n:
        d = filed[order[i]]
        while i < n and filed[order[i]] == d:
            j = order[i]
            known.setdefault(int(end[j]), float(value[j]))
            i += 1
        last = max(known)
        prev = [e for e in known if YEAR_DAYS[0] <= last - e <= YEAR_DAYS[1]]
        pe = max(prev) if prev else None
        out.append((int(d), last, known[last], pe, known[pe] if pe is not None else np.nan))
    df = pd.DataFrame(out, columns=cols)
    df["filed"] = _from_days(df["filed"])
    df["end"] = _from_days(df["end"])
    df["end_prev"] = pd.to_datetime(
        [
            None if x is None or pd.isna(x) else pd.Timestamp(int(x), unit="D")
            for x in df["end_prev"]
        ]
    )
    return df


def as_of(events: pd.DataFrame, weeks: pd.DatetimeIndex, cols: Iterable[str]) -> pd.DataFrame:
    """Each column's value on each week: the last event filed strictly before it, if not stale."""
    out = pd.DataFrame(index=weeks, columns=list(cols), dtype=object)
    if events.empty:
        return out
    ev = events.sort_values("filed")
    filed = ev["filed"].to_numpy(dtype="datetime64[ns]")
    idx = np.searchsorted(filed, weeks.to_numpy(dtype="datetime64[ns]"), side="left") - 1
    has = idx >= 0
    pick = ev.iloc[np.where(has, idx, 0)].reset_index(drop=True)
    fresh = has & (
        (weeks.to_numpy(dtype="datetime64[ns]") - pick["end"].to_numpy(dtype="datetime64[ns]"))
        <= np.timedelta64(STALE_DAYS, "D")
    )
    for c in cols:
        vals = pick[c].to_numpy()
        out[c] = np.where(fresh, vals, None)
    return out


def _ratio_at(ratio: pd.Series, dates: np.ndarray) -> np.ndarray:
    """Raw/adjusted price ratio on or before each date (first known ratio before the data)."""
    r = ratio.dropna()
    if r.empty:
        return np.full(len(dates), np.nan)
    pos = np.searchsorted(r.index.to_numpy(dtype="datetime64[ns]"), dates, side="right") - 1
    vals = r.to_numpy()[np.clip(pos, 0, len(r) - 1)]
    return np.where(pd.isna(dates), np.nan, vals)


def split_factor(ratio: pd.Series, ref_dates: np.ndarray, at: pd.DatetimeIndex) -> np.ndarray:
    """Multiplier for a share count dated `ref_dates` to be in shares as of `at` (splits only)."""
    ref = _ratio_at(ratio, ref_dates)
    now = _ratio_at(ratio, at.to_numpy(dtype="datetime64[ns]"))
    with np.errstate(invalid="ignore", divide="ignore"):
        f = ref / now
    small = (f >= SPLIT_IGNORE[0]) & (f <= SPLIT_IGNORE[1])
    return np.where(np.isnan(f) | small, 1.0, f)


def build_tables(
    facts: pd.DataFrame,
    symbol_cik: dict[str, int],
    weeks: pd.DatetimeIndex,
    daily_close: pd.DataFrame,
    daily_close_raw: pd.DataFrame,
    weekly_close_raw: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Weekly tables (weeks x symbols) for every fundamental input the features use.

    Keys: <flow> (TTM), revenue_prev, net_income_prev, net_income_q, net_income_q_yago,
    <stock> (latest), assets_prev, shares_prev (both split-adjusted for shares),
    market_cap.
    """
    symbols = list(weekly_close_raw.columns)
    names = [
        *FLOW_ITEMS,
        "revenue_prev",
        "net_income_prev",
        "net_income_q",
        "net_income_q_yago",
        *STOCK_ITEMS,
        "assets_prev",
        "shares_prev",
        "market_cap",
    ]
    tables = {n: pd.DataFrame(np.nan, index=weeks, columns=symbols) for n in names}
    by_cik = {cik: g for cik, g in facts.groupby("cik")} if len(facts) else {}
    ratio = (daily_close_raw / daily_close).reindex(columns=symbols)
    cache: dict[int, dict[str, pd.DataFrame]] = {}
    for sym in symbols:
        cik = symbol_cik.get(sym)
        if cik is None or cik not in by_cik:
            continue
        if cik not in cache:
            g = by_cik[cik]
            per = {}
            for item in FLOW_ITEMS:
                ev = flow_events(g[g["item"] == item])
                per[item] = as_of(ev, weeks, ["ttm", "ttm_prev", "q_last", "q_yago"])
            for item in STOCK_ITEMS:
                ev = stock_events(g[g["item"] == item])
                per[item] = as_of(ev, weeks, ["value", "value_prev", "end", "end_prev"])
            cache[cik] = per
        per = cache[cik]
        for item in FLOW_ITEMS:
            tables[item][sym] = per[item]["ttm"].astype(float).to_numpy()
        tables["revenue_prev"][sym] = per["revenue"]["ttm_prev"].astype(float).to_numpy()
        tables["net_income_prev"][sym] = per["net_income"]["ttm_prev"].astype(float).to_numpy()
        tables["net_income_q"][sym] = per["net_income"]["q_last"].astype(float).to_numpy()
        tables["net_income_q_yago"][sym] = per["net_income"]["q_yago"].astype(float).to_numpy()
        for item in ("assets", "liabilities", "equity"):
            tables[item][sym] = per[item]["value"].astype(float).to_numpy()
        tables["assets_prev"][sym] = per["assets"]["value_prev"].astype(float).to_numpy()
        sh = per["shares"]
        ref = pd.to_datetime(sh["end"]).to_numpy(dtype="datetime64[ns]")
        ref_prev = pd.to_datetime(sh["end_prev"]).to_numpy(dtype="datetime64[ns]")
        shares = sh["value"].astype(float).to_numpy() * split_factor(ratio[sym], ref, weeks)
        shares_prev = sh["value_prev"].astype(float).to_numpy() * split_factor(
            ratio[sym], ref_prev, weeks
        )
        tables["shares"][sym] = shares
        tables["shares_prev"][sym] = shares_prev
        tables["market_cap"][sym] = shares * weekly_close_raw[sym].to_numpy(dtype=float)
    return tables


def load_facts(conn) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(fundamentals rows, company_ciks rows) from Postgres."""
    facts = pd.read_sql(
        sa.text("SELECT cik, item, period_start, period_end, filed, value FROM fundamentals"), conn
    )
    ciks = pd.read_sql(sa.text("SELECT symbol, cik, sic FROM company_ciks"), conn)
    return facts, ciks
