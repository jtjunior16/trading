"""Rebuild S&P 500 membership history from Wikipedia and store it in Postgres.

Run: uv run --env-file .env python -m trading.load_sp500

Replaces sp500_changes and sp500_membership in one transaction, then prints
checks: parse warnings, anomalies (unmatched additions/removals, usually renames
to add to config.yaml sp500.ticker_renames), and the member count per trading
day since alpaca.start_date, which should stay near 503.
"""

from datetime import date

import pandas as pd
import sqlalchemy as sa
import yaml

from trading.config import CONFIG_PATH, load_settings, require_env
from trading.sp500 import (
    CHANGES_PAGE,
    CURRENT_PAGE,
    Change,
    build_membership,
    fetch_wikitext,
    members_on,
    parse_changes,
    parse_current,
)

EXPECTED_COUNT = range(495, 512)  # ~503 tickers; spin-offs briefly push it higher


def load_renames() -> dict[str, str]:
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    renames = (raw.get("sp500") or {}).get("ticker_renames") or {}
    return {str(k).upper(): str(v).upper() for k, v in renames.items()}


def write_tables(
    conn: sa.Connection, changes: list[Change], periods: pd.DataFrame, current_info: pd.DataFrame
) -> None:
    conn.execute(sa.text("DELETE FROM sp500_changes"))
    conn.execute(sa.text("DELETE FROM sp500_membership"))
    if changes:
        conn.execute(
            sa.text(
                "INSERT INTO sp500_changes (effective_date, added_ticker, added_name, "
                "removed_ticker, removed_name, reason) VALUES (:effective_date, :added_ticker, "
                ":added_name, :removed_ticker, :removed_name, :reason)"
            ),
            [c.__dict__ for c in changes],
        )
    rows = periods.merge(current_info, on="symbol", how="left")
    rows = rows.astype(object).where(rows.notna(), None)
    if len(rows):
        conn.execute(
            sa.text(
                "INSERT INTO sp500_membership (symbol, start_date, end_date, name, sector, "
                "sub_industry, cik) VALUES (:symbol, :start_date, :end_date, :name, :sector, "
                ":sub_industry, :cik)"
            ),
            rows[
                ["symbol", "start_date", "end_date", "name", "sector", "sub_industry", "cik"]
            ].to_dict("records"),
        )


def daily_counts(periods: pd.DataFrame, start: date, end: date) -> pd.Series:
    days = pd.bdate_range(start, end)
    return pd.Series({d.date(): len(members_on(periods, d.date())) for d in days})


def main() -> None:
    settings = load_settings()
    current = parse_current(fetch_wikitext(CURRENT_PAGE))
    changes, warnings = parse_changes(fetch_wikitext(CHANGES_PAGE))
    periods, anomalies = build_membership(current, changes, load_renames())
    info = pd.DataFrame(
        [(m.symbol, m.sector, m.sub_industry, m.cik) for m in current],
        columns=["symbol", "sector", "sub_industry", "cik"],
    )

    engine = sa.create_engine(require_env("DATABASE_URL"))
    with engine.begin() as conn:
        write_tables(conn, changes, periods, info)

    print(f"Current members: {len(current)} | changes: {len(changes)} | periods: {len(periods)}")
    for w in warnings:
        print(f"  parse warning: {w}")
    start = settings.start_date
    recent = [a for a in anomalies if a[:10] >= start.isoformat()]
    print(f"Anomalies: {len(anomalies)} total, {len(recent)} since {start}")
    for a in recent:
        print(f"  {a}")

    counts = daily_counts(periods, start, date.today())
    off = counts[~counts.isin(EXPECTED_COUNT)]
    print(f"Members per business day since {start}: min {counts.min()}, max {counts.max()}")
    if len(off):
        print(f"  {len(off)} days outside {EXPECTED_COUNT.start}-{EXPECTED_COUNT.stop - 1}:")
        print(off.head(20).to_string())
    since = periods["end_date"].isna() | (periods["end_date"] > start)
    print(
        f"Tickers that were members at any point since {start}: {periods[since].symbol.nunique()}"
    )


if __name__ == "__main__":
    main()
