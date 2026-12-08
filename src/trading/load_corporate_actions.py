"""Load Alpaca corporate actions for S&P 500 member tickers into Postgres.

Run: uv run --env-file .env python -m trading.load_corporate_actions

Fetches cash/stock/stock-and-cash mergers, name changes and worthless removals
since alpaca.start_date for every member ticker (and predecessor ticker), then
replaces the corporate_actions table. Alpaca's coverage starts in mid-2019.
Needs sp500_membership loaded first (trading.load_sp500).
"""

from datetime import date, datetime

import pandas as pd
import sqlalchemy as sa
from alpaca.data.enums import CorporateActionsType
from alpaca.data.historical.corporate_actions import CorporateActionsClient
from alpaca.data.requests import CorporateActionsRequest

from trading.alpaca_bars import MARKET_TZ
from trading.config import load_settings, require_env
from trading.data import load_membership
from trading.load_bars import load_predecessors

# Alpaca's plural response keys -> our type names
TYPES = {
    "cash_mergers": "cash_merger",
    "stock_mergers": "stock_merger",
    "stock_and_cash_mergers": "stock_and_cash_merger",
    "name_changes": "name_change",
    "worthless_removals": "worthless_removal",
}
COLUMNS = [
    "id",
    "type",
    "symbol",
    "cusip",
    "new_symbol",
    "new_cusip",
    "cash_rate",
    "stock_rate",
    "process_date",
    "effective_date",
    "payable_date",
]
BATCH_SYMBOLS = 100
REQUEST_LIMIT = 100_000  # the request's default limit (1,000) caps the total, not a page


def fetch_actions(
    client: CorporateActionsClient, symbols: list[str], start: date, end: date
) -> dict[str, list[dict]]:
    """Raw actions keyed by Alpaca's type name, for `symbols` in batches."""
    types = [CorporateActionsType(t) for t in TYPES.values()]
    out: dict[str, list[dict]] = {}
    for i in range(0, len(symbols), BATCH_SYMBOLS):
        req = CorporateActionsRequest(
            symbols=symbols[i : i + BATCH_SYMBOLS],
            types=types,
            start=start,
            end=end,
            limit=REQUEST_LIMIT,
        )
        for key, items in client.get_corporate_actions(req).items():
            out.setdefault(key, []).extend(items)
    return out


def normalize(raw: dict[str, list[dict]]) -> pd.DataFrame:
    """One row per action in the corporate_actions table's shape, de-duplicated by id."""
    rows = []
    for key, items in raw.items():
        kind = TYPES.get(key)
        if kind is None:
            continue
        for x in items:
            row = {
                "id": x["id"],
                "type": kind,
                "process_date": x.get("process_date"),
                "effective_date": x.get("effective_date"),
                "payable_date": x.get("payable_date"),
                "new_symbol": None,
                "new_cusip": None,
                "cash_rate": None,
                "stock_rate": None,
            }
            if kind == "name_change":
                row |= {
                    "symbol": x.get("old_symbol"),
                    "cusip": x.get("old_cusip"),
                    "new_symbol": x.get("new_symbol"),
                    "new_cusip": x.get("new_cusip"),
                }
            elif kind == "worthless_removal":
                row |= {"symbol": x.get("symbol"), "cusip": x.get("cusip")}
            else:
                row |= {
                    "symbol": x.get("acquiree_symbol"),
                    "cusip": x.get("acquiree_cusip"),
                    "new_symbol": x.get("acquirer_symbol"),
                    "new_cusip": x.get("acquirer_cusip"),
                }
                per = x.get("acquiree_rate") or 1.0
                if kind == "cash_merger":
                    row["cash_rate"] = x.get("rate")
                else:
                    if x.get("acquirer_rate") is not None:
                        row["stock_rate"] = x["acquirer_rate"] / per
                    if x.get("cash_rate") is not None:
                        row["cash_rate"] = x["cash_rate"] / per
            rows.append(row)
    df = pd.DataFrame(rows, columns=COLUMNS)
    df = df[df["symbol"].notna() & df["process_date"].notna()]
    for col in ("process_date", "effective_date", "payable_date"):
        df[col] = pd.to_datetime(df[col]).dt.date
    df = df.drop_duplicates("id").sort_values(["process_date", "symbol"], ignore_index=True)
    return df.astype(object).where(df.notna(), None)


def write_actions(conn: sa.Connection, actions: pd.DataFrame) -> int:
    conn.execute(sa.text("DELETE FROM corporate_actions"))
    if actions.empty:
        return 0
    cols = ", ".join(COLUMNS)
    params = ", ".join(f":{c}" for c in COLUMNS)
    conn.execute(
        sa.text(f"INSERT INTO corporate_actions ({cols}) VALUES ({params})"),
        actions[COLUMNS].to_dict("records"),
    )
    return len(actions)


def main() -> None:
    settings = load_settings()
    engine = sa.create_engine(require_env("DATABASE_URL"))
    periods = load_membership(engine, since=settings.start_date)
    olds = {t for pairs in load_predecessors().values() for t, _ in pairs}
    symbols = sorted(set(periods["symbol"]) | olds)
    client = CorporateActionsClient(
        require_env("ALPACA_API_KEY"), require_env("ALPACA_SECRET_KEY"), raw_data=True
    )
    today = datetime.now(MARKET_TZ).date()
    actions = normalize(fetch_actions(client, symbols, settings.start_date, today))
    with engine.begin() as conn:
        n = write_actions(conn, actions)
    print(f"Corporate actions for {len(symbols)} tickers since {settings.start_date}: {n} rows")
    print(actions.groupby("type").size().to_string())
    first = actions["process_date"].min() if n else None
    print(f"Earliest action: {first} (Alpaca's coverage starts in mid-2019)")


if __name__ == "__main__":
    main()
