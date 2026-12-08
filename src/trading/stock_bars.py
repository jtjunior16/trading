"""Shape Alpaca bars for S&P 500 members into one clean history per company.

Alpaca serves each ticker point-in-time: bars belong to whatever security used
the ticker on that date. Two consequences for a membership-based universe:

1. Renamed companies: history before a ticker change sits under the old ticker
   (CTRA's bars start in 2021; before that the company traded as COG).
   `stitch_predecessors` adds the old ticker's bars dated before the company's
   own latest run of bars, relabeled to the member symbol.
2. Reused tickers: after a company delists, its ticker can pass to another
   security (APC, CAM, NFX ...). `bound_to_membership` splits each symbol's bars
   into runs at gaps longer than `max_gap` sessions and keeps only runs that
   overlap a membership period. A company that leaves the index but keeps
   trading keeps its whole run, so the engine doesn't see a false delisting.

Reuse with no gap (old Alcoa -> new Alcoa as AA on 2016-11-01) can't be detected
from bars alone; those cases are rare and listed in docs/journal.md.
"""

from datetime import date

import numpy as np
import pandas as pd

from trading.sp500 import membership_mask

MAX_GAP = 20  # sessions with no bar before a run is split (halts are shorter)
# Sessions kept after a symbol's last removal: enough for a monthly or quarterly
# rebalance to sell at a real price, short enough to stay clear of most ticker reuse.
TAIL_SESSIONS = 63

Predecessors = dict[str, list[tuple[str, date | None]]]
PRICE_COLUMNS = ["open", "high", "low", "close", "vwap"]


def _run_ids(symbols: pd.Series, dates: pd.Series, cal: np.ndarray, max_gap: int) -> pd.Series:
    """Run number per row (rows sorted by symbol, date): increments after a long gap."""
    pos = pd.Series(np.searchsorted(cal, dates.to_numpy()), index=dates.index)
    gap = pos.groupby(symbols).diff().fillna(1) - 1
    return (gap > max_gap).groupby(symbols).cumsum()


def _calendar(calendar) -> np.ndarray:
    return np.array(sorted(pd.to_datetime(pd.Index(calendar)).date))


def stitch_predecessors(
    bars: pd.DataFrame,
    predecessors: Predecessors,
    calendar: pd.DatetimeIndex | list,
    max_gap: int = MAX_GAP,
) -> pd.DataFrame:
    """Prepend predecessor-ticker bars to each symbol's history.

    `bars` holds daily_bars rows (both adjustments) for the symbols and their
    predecessors. `predecessors` maps a symbol to (earlier ticker, switch date)
    pairs, newest first. The switch date is the first day served by the
    symbol's own ticker: its own bars before it are dropped and the
    predecessor's bars before it are used. Without a switch date, the seam is
    the start of the symbol's latest run of bars (see `bound_to_membership`),
    since earlier own bars belong to another security that used the ticker
    before. A symbol with no bars of its own takes all of the predecessor's bars.

    Adjusted ("all") prices of the prepended segment are scaled so the close is
    unchanged across the seam. A rename often coincides with a merger ratio or a
    spin-off that the two tickers' adjustment factors don't reconcile, so a
    zero-return seam day is safer than a computed one. Raw prices are left as
    traded. Rows for predecessor tickers stay in the result under their own symbol.
    """
    if bars.empty or not predecessors:
        return bars
    cal = _calendar(calendar)
    out = [bars[~bars["symbol"].isin(predecessors)]]
    for sym, olds in predecessors.items():
        own = bars[bars["symbol"] == sym].sort_values(["adjustment", "date"])
        for old, switch in olds:
            seg = bars[bars["symbol"] == old]
            seam = switch
            if seam is None and not own.empty:
                days = own[["symbol", "date"]].drop_duplicates().sort_values("date")
                runs = _run_ids(days["symbol"], days["date"], cal, max_gap)
                seam = days.loc[runs == runs.max(), "date"].min()
            if seam is not None:
                own = own[own["date"] >= seam]
                seg = seg[seg["date"] < seam]
            if seg.empty:
                continue
            seg = seg.copy()
            seg["symbol"] = sym
            factor = _seam_factor(seg, own)
            if factor != 1.0:
                adj = seg["adjustment"] == "all"
                for col in PRICE_COLUMNS:
                    vals = pd.to_numeric(seg.loc[adj, col], errors="coerce") * factor
                    seg[col] = seg[col].astype(object)
                    seg.loc[adj, col] = vals.astype(object).where(vals.notna(), None)
            own = pd.concat([seg, own], ignore_index=True)
        out.append(own)
    result = pd.concat([f for f in out if not f.empty], ignore_index=True)
    return result.sort_values(["symbol", "adjustment", "date"], ignore_index=True)


def _seam_factor(seg: pd.DataFrame, own: pd.DataFrame) -> float:
    """Scale for the segment's adjusted prices: own first adjusted close / segment last."""
    new = own[own["adjustment"] == "all"].sort_values("date")
    old = seg[seg["adjustment"] == "all"].sort_values("date")
    if new.empty or old.empty:
        return 1.0
    first, last = float(new["close"].iloc[0]), float(old["close"].iloc[-1])
    return first / last if last else 1.0


def bound_to_membership(
    bars: pd.DataFrame,
    periods: pd.DataFrame,
    calendar: pd.DatetimeIndex | list,
    max_gap: int = MAX_GAP,
    tail: int = TAIL_SESSIONS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep only bar runs that overlap one of the symbol's membership periods.

    A run is a stretch of a symbol's bars with no more than `max_gap` missing
    sessions between consecutive bars, counted on `calendar` (the trading days).
    A run overlaps a period [start, end) if it has a bar on or after `start` and
    before `end` (None = open). Symbols without periods are dropped. Bars more
    than `tail` sessions after a symbol's last removal are dropped too.
    Returns (kept rows, dropped stretches: symbol, first, last, bars).
    """
    cols = ["symbol", "first", "last", "bars"]
    if bars.empty:
        return bars, pd.DataFrame(columns=cols)
    cal = _calendar(calendar)
    days = bars[["symbol", "date"]].drop_duplicates().sort_values(["symbol", "date"])
    days = days.assign(run=_run_ids(days["symbol"], days["date"], cal, max_gap))
    runs = days.groupby(["symbol", "run"])["date"].agg(first="min", last="max", bars="count")
    runs = runs.reset_index()

    merged = runs.merge(periods[["symbol", "start_date", "end_date"]], on="symbol")
    starts_ok = merged["start_date"].isna() | (merged["last"] >= merged["start_date"])
    ends_ok = merged["end_date"].isna() | (merged["first"] < merged["end_date"])
    good = merged.loc[starts_ok & ends_ok, ["symbol", "run"]].drop_duplicates()

    runs = runs.merge(good.assign(keep=True), on=["symbol", "run"], how="left")
    keep_days = days.merge(runs.loc[runs["keep"].eq(True), ["symbol", "run"]])
    dropped = [runs.loc[runs["keep"].ne(True), cols]]

    # Tail cap: symbols whose periods are all closed keep `tail` sessions after the last end.
    ends = periods.groupby("symbol")["end_date"].agg(lambda e: None if e.isna().any() else e.max())
    last_end = keep_days["symbol"].map(ends)
    capped = last_end.notna()
    limit = np.full(len(keep_days), len(cal) + tail)
    limit[capped.to_numpy()] = np.searchsorted(cal, last_end[capped].to_numpy()) + tail
    late = np.searchsorted(cal, keep_days["date"].to_numpy()) >= limit
    if late.any():
        cut = keep_days[late].groupby("symbol")["date"].agg(first="min", last="max", bars="count")
        dropped.append(cut.reset_index())
        keep_days = keep_days[~late]

    kept = bars.merge(keep_days[["symbol", "date"]], on=["symbol", "date"])
    dropped = pd.concat([d for d in dropped if len(d)] or [pd.DataFrame(columns=cols)])
    return kept, dropped.sort_values(["symbol", "first"], ignore_index=True)


def coverage(
    periods: pd.DataFrame, bar_days: pd.DataFrame, calendar: pd.DatetimeIndex
) -> tuple[pd.DataFrame, pd.Series]:
    """How many members had a bar on each trading day.

    `bar_days` has one row per (symbol, date) with a bar. Returns a daily table
    (members, priced, share) and the number of member-days without a bar per
    symbol (only symbols with at least one).
    """
    calendar = pd.DatetimeIndex(calendar)
    mask = membership_mask(periods, calendar)
    grid = np.zeros(mask.shape, dtype=bool)
    days = bar_days[bar_days["symbol"].isin(mask.columns)]
    rows = calendar.get_indexer(pd.to_datetime(days["date"]))
    ok = rows >= 0
    grid[rows[ok], mask.columns.get_indexer(days["symbol"])[ok]] = True
    have = pd.DataFrame(grid, index=calendar, columns=mask.columns)
    members = mask.sum(axis=1)
    priced = (mask & have).sum(axis=1)
    daily = pd.DataFrame({"members": members, "priced": priced, "share": priced / members})
    missing = (mask & ~have).sum(axis=0)
    return daily, missing[missing > 0].sort_values(ascending=False)


# Adjusted/raw ratio change that counts as an adjustment event (dividends move it ~0-2%).
RATIO_JUMP = 0.05


def repair_spinoffs(bars: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Undo Alpaca's inverted spin-off adjustments in the adjusted ("all") series.

    Alpaca adjusts prices before a spin-off ex-date by roughly the reciprocal of
    the right factor (x2-5 instead of x0.2-0.5), so the ex-date shows a fake
    -70% to -85% return. A correct adjustment (split, dividend, spin-off) moves
    the return towards zero relative to the raw return; a broken one moves it
    away. A day is flagged when the adjusted/raw close ratio changes by more
    than RATIO_JUMP and |adjusted return| > |raw return|. Adjusted prices
    before a flagged day are scaled so that day's adjusted return is zero
    (shareholders' true return on a spin-off day is roughly the market's move).

    Returns (bars with repaired adjusted prices, events: symbol, date,
    raw_return, adj_return, factor).
    """
    cols = ["symbol", "date", "raw_return", "adj_return", "factor"]
    if bars.empty:
        return bars, pd.DataFrame(columns=cols)
    raw = bars.loc[bars["adjustment"] == "raw", ["symbol", "date", "close"]]
    adj = bars.loc[bars["adjustment"] == "all", ["symbol", "date", "close"]]
    both = raw.merge(adj, on=["symbol", "date"], suffixes=("_raw", "_adj"))
    both = both.sort_values(["symbol", "date"], ignore_index=True)
    r = pd.to_numeric(both["close_raw"], errors="coerce").astype(float)
    a = pd.to_numeric(both["close_adj"], errors="coerce").astype(float)
    g = both["symbol"]
    same = g.eq(g.shift())
    raw_ret = r / r.shift() - 1
    adj_ret = a / a.shift() - 1
    jump = ((a / r) / (a / r).shift() - 1).abs()
    flag = same & (jump > RATIO_JUMP) & (adj_ret.abs() > raw_ret.abs())
    if not flag.any():
        return bars, pd.DataFrame(columns=cols)

    factor = pd.Series(1.0, index=both.index)
    factor[flag] = (a / a.shift())[flag]
    # Each date's scale is the product of the factors of the flagged days after it.
    later = factor.groupby(g).transform(lambda f: f[::-1].cumprod()[::-1].shift(-1).fillna(1.0))
    events = both.loc[flag, ["symbol", "date"]].assign(
        raw_return=raw_ret[flag], adj_return=adj_ret[flag], factor=factor[flag]
    )
    scale = both[["symbol", "date"]].assign(scale=later)

    out = bars.merge(scale, on=["symbol", "date"], how="left")
    rows = (out["adjustment"] == "all") & out["scale"].notna() & out["scale"].ne(1.0)
    for col in PRICE_COLUMNS:
        vals = pd.to_numeric(out.loc[rows, col], errors="coerce") * out.loc[rows, "scale"]
        out[col] = out[col].astype(object)
        out.loc[rows, col] = vals.astype(object).where(vals.notna(), None)
    out = out.drop(columns="scale")
    return out, events[cols].reset_index(drop=True)
