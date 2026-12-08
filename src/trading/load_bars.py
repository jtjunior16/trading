"""Load daily bars for the ETF universe and every S&P 500 member since start_date.

Run: uv run --env-file .env python -m trading.load_bars

Every run reloads the full history (raw and adjusted), because adjusted prices
change retroactively after each dividend or split. Each batch of symbols is
replaced in one transaction: old rows deleted, new rows inserted. Only completed
sessions are loaded: the range ends yesterday, New York time.

ETFs (config.yaml `universe`) are loaded as Alpaca serves them. S&P 500 members
(the sp500_membership table, see trading.load_sp500) are stitched to their
predecessor tickers and bounded to bar runs that overlap their membership
(trading.stock_bars). The run ends with checks: tickers with no bars, runs
dropped as belonging to another security, and per-day member price coverage.
"""

from datetime import date, datetime

import pandas as pd
import sqlalchemy as sa
import yaml
from alpaca.data.historical import StockHistoricalDataClient
from sqlalchemy.dialects.postgresql import insert

from trading.alpaca_bars import ADJUSTMENTS, COLUMNS, MARKET_TZ, fetch_daily_bars
from trading.config import CONFIG_PATH, load_settings, require_env
from trading.data import load_membership
from trading.load_sp500 import load_renames
from trading.stock_bars import (
    Predecessors,
    bound_to_membership,
    coverage,
    repair_spinoffs,
    stitch_predecessors,
)

CHUNK_ROWS = 5000
BATCH_SYMBOLS = 100  # symbols per Alpaca request and per transaction
MIN_COVERAGE = 0.99  # report days where fewer members than this had a bar

daily_bars = sa.Table(
    "daily_bars",
    sa.MetaData(),
    sa.Column("symbol", sa.String),
    sa.Column("date", sa.Date),
    sa.Column("adjustment", sa.String),
    sa.Column("open", sa.Numeric),
    sa.Column("high", sa.Numeric),
    sa.Column("low", sa.Numeric),
    sa.Column("close", sa.Numeric),
    sa.Column("volume", sa.Numeric),
    sa.Column("trade_count", sa.BigInteger),
    sa.Column("vwap", sa.Numeric),
    sa.Column("feed", sa.String),
    sa.Column("loaded_at", sa.DateTime(timezone=True)),
)
KEY = ["symbol", "date", "adjustment"]


def upsert_bars(conn: sa.Connection, bars: pd.DataFrame) -> int:
    """Insert bars, overwriting any existing row with the same key. Returns rows written."""
    if bars.empty:
        return 0
    # NaN/NA would reach Postgres as NaN (or fail on integer columns); send NULL instead.
    records = bars.astype(object).where(bars.notna(), None).to_dict("records")
    stmt = insert(daily_bars)
    update = {c: stmt.excluded[c] for c in bars.columns if c not in KEY}
    update["loaded_at"] = sa.func.now()
    stmt = stmt.on_conflict_do_update(index_elements=KEY, set_=update)
    for i in range(0, len(records), CHUNK_ROWS):
        conn.execute(stmt, records[i : i + CHUNK_ROWS])
    return len(records)


def replace_bars(conn: sa.Connection, symbols: list[str], bars: pd.DataFrame) -> int:
    """Delete every bar for `symbols`, then insert `bars`. Run inside a transaction."""
    conn.execute(sa.text("DELETE FROM daily_bars WHERE symbol = ANY(:s)"), {"s": list(symbols)})
    return upsert_bars(conn, bars)


def load_predecessors() -> Predecessors:
    """Member symbol -> (earlier Alpaca ticker, switch date or None), newest first.

    `sp500.predecessor_tickers` entries are either a list of tickers (switch
    found automatically) or a mapping of ticker to switch date. Every
    `sp500.ticker_renames` entry is added inverted (old ticker fills the new
    one) unless the symbol already has an explicit entry.
    """
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    extra = (raw.get("sp500") or {}).get("predecessor_tickers") or {}
    result: Predecessors = {}
    for sym, olds in extra.items():
        pairs = olds.items() if isinstance(olds, dict) else ((t, None) for t in olds)
        result[str(sym).upper()] = [(str(t).upper(), _as_date(d)) for t, d in pairs]
    for old, new in load_renames().items():
        if new not in result:
            result[new] = [(old, None)]
    return result


def _as_date(value) -> date | None:
    if value is None or isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def fetch_both(client, symbols, start: date, end: date, feed: str) -> pd.DataFrame:
    frames = [fetch_daily_bars(client, symbols, start, end, adj, feed) for adj in ADJUSTMENTS]
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)


def main() -> None:
    settings = load_settings()
    client = StockHistoricalDataClient(
        require_env("ALPACA_API_KEY"), require_env("ALPACA_SECRET_KEY")
    )
    engine = sa.create_engine(require_env("DATABASE_URL"))
    today = datetime.now(MARKET_TZ).date()
    start, feed = settings.start_date, settings.feed
    periods = load_membership(engine, since=start)
    etfs = settings.symbols
    members = sorted(set(periods["symbol"]) - set(etfs))
    predecessors = load_predecessors()
    print(
        f"Loading {len(etfs)} ETFs and {len(members)} S&P 500 members, "
        f"{start} to before {today}, feed={feed}"
    )

    etf_bars, repairs = repair_spinoffs(fetch_both(client, etfs, start, today, feed))
    repaired = [repairs]
    with engine.begin() as conn:
        n = replace_bars(conn, etfs, etf_bars)
    print(f"  ETFs: {n} rows")
    calendar = pd.DatetimeIndex(sorted(etf_bars["date"].unique()))

    # One request per predecessor ticker: Alpaca drops an old ticker's bars when its
    # successor is in the same request (DLPH with APTV).
    olds_needed = sorted({t for s in members for t, _ in predecessors.get(s, [])})
    pred_bars, repairs = repair_spinoffs(
        pd.concat(
            [fetch_both(client, [t], start, today, feed) for t in olds_needed],
            ignore_index=True,
        )
    )
    repaired.append(repairs)
    print(f"  predecessor tickers: {len(olds_needed)}, {len(pred_bars)} rows fetched")

    kept_days, dropped, own_missing, total = [], [], [], 0
    for i in range(0, len(members), BATCH_SYMBOLS):
        batch = members[i : i + BATCH_SYMBOLS]
        olds = {s: predecessors[s] for s in batch if s in predecessors}
        bars = fetch_both(client, batch, start, today, feed)
        own_missing += sorted(set(batch) - set(bars["symbol"]))
        bars, repairs = repair_spinoffs(bars)
        repaired.append(repairs)
        mine = pred_bars[pred_bars["symbol"].isin({t for ts in olds.values() for t, _ in ts})]
        bars = pd.concat([bars, mine], ignore_index=True)
        bars = stitch_predecessors(bars, olds, calendar)
        bars = bars[bars["symbol"].isin(batch)]
        bars, cut = bound_to_membership(bars, periods, calendar)
        with engine.begin() as conn:
            total += replace_bars(conn, batch, bars)
        raw = bars[bars["adjustment"] == "raw"]
        kept_days.append(raw[["symbol", "date"]])
        dropped.append(cut)
        print(f"  members {i + 1}-{i + len(batch)}: {total} rows so far", flush=True)

    report(periods, members, pd.concat(kept_days), pd.concat(dropped), own_missing, calendar)
    repaired = pd.concat([r for r in repaired if len(r)] or [pd.DataFrame()])
    print(f"\nSpin-off adjustments repaired (adjusted return set to 0): {len(repaired)}")
    if len(repaired):
        print(repaired.round(4).to_string(index=False))


def report(periods, members, kept_days, dropped, own_missing, calendar) -> None:
    loaded = set(kept_days["symbol"])
    print(f"\nMembers with bars: {len(loaded)} of {len(members)}")
    if own_missing:
        print(f"No bars under their own ticker: {', '.join(own_missing)}")
    none = sorted(set(members) - loaded)
    if none:
        print(f"No bars kept at all: {', '.join(none)}")
    if len(dropped):
        print(f"\nBars dropped (outside membership or past the tail cap): {len(dropped)}")
        print(dropped.to_string(index=False))
    daily, missing = coverage(periods, kept_days, calendar)
    low = daily[daily["share"] < MIN_COVERAGE]
    print(
        f"\nMember price coverage per trading day: min {daily['share'].min():.1%}, "
        f"mean {daily['share'].mean():.2%}; {len(low)} days below {MIN_COVERAGE:.0%}"
    )
    if len(missing):
        print("Member-days without a bar, by symbol:")
        print(missing.head(25).to_string())


if __name__ == "__main__":
    main()
