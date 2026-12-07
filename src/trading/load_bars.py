"""Load daily bars for the configured universe from Alpaca into Postgres.

Run: uv run --env-file .env python -m trading.load_bars

Phase 1 reloads the full history (raw and adjusted) on every run and upserts
it, because adjusted prices change retroactively after each dividend or split.
Only completed sessions are loaded: the range ends yesterday, New York time.
"""

from datetime import datetime

import pandas as pd
import sqlalchemy as sa
from alpaca.data.historical import StockHistoricalDataClient
from sqlalchemy.dialects.postgresql import insert

from trading.alpaca_bars import ADJUSTMENTS, MARKET_TZ, fetch_daily_bars
from trading.config import load_settings, require_env

CHUNK_ROWS = 5000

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


def main() -> None:
    settings = load_settings()
    client = StockHistoricalDataClient(
        require_env("ALPACA_API_KEY"), require_env("ALPACA_SECRET_KEY")
    )
    engine = sa.create_engine(require_env("DATABASE_URL"))
    today = datetime.now(MARKET_TZ).date()
    symbols = settings.symbols
    print(
        f"Loading {len(symbols)} symbols, {settings.start_date} to before {today}, "
        f"feed={settings.feed}"
    )

    summary = {}
    for adjustment in ADJUSTMENTS:
        bars = fetch_daily_bars(
            client, symbols, settings.start_date, today, adjustment, settings.feed
        )
        with engine.begin() as conn:
            n = upsert_bars(conn, bars)
        print(f"  {adjustment}: {n} rows upserted")
        summary[adjustment] = bars.groupby("symbol")["date"].agg(["count", "min", "max"])

    raw = summary["raw"]
    missing = sorted(set(symbols) - set(raw.index))
    print("\nRaw bars per symbol:")
    print(raw.rename(columns={"count": "bars", "min": "first", "max": "last"}).to_string())
    if missing:
        print(f"\nNo bars returned for: {', '.join(missing)}")


if __name__ == "__main__":
    main()
