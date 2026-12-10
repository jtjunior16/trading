"""Read market data from Postgres into the shapes backtests use."""

from collections.abc import Sequence
from datetime import date

import pandas as pd
import sqlalchemy as sa

FIELDS = ("open", "high", "low", "close", "volume", "vwap")


def load_prices(
    conn: sa.Connection | sa.Engine,
    symbols: Sequence[str] | None = None,
    start: date | None = None,
    end: date | None = None,
    adjustment: str = "all",
    field: str = "close",
) -> pd.DataFrame:
    """Wide price table: one row per date, one column per symbol, NaN where no bar.

    `adjustment="all"` (split + dividend adjusted) is right for return calculations.
    `end` is inclusive. `symbols=None` loads every symbol in the table.
    """
    if field not in FIELDS:
        raise ValueError(f"field must be one of {FIELDS}, got {field!r}")
    if adjustment not in ("raw", "all"):
        raise ValueError(f"adjustment must be 'raw' or 'all', got {adjustment!r}")
    sql = f"SELECT date, symbol, {field} AS value FROM daily_bars WHERE adjustment = :adj"
    params: dict = {"adj": adjustment}
    if symbols is not None:
        sql += " AND symbol = ANY(:symbols)"
        params["symbols"] = list(symbols)
    if start is not None:
        sql += " AND date >= :start"
        params["start"] = start
    if end is not None:
        sql += " AND date <= :end"
        params["end"] = end
    long = pd.read_sql(sa.text(sql), conn, params=params)
    if long.empty:
        return pd.DataFrame(columns=list(symbols or []), dtype=float)
    wide = long.pivot(index="date", columns="symbol", values="value").astype(float)
    wide.index = pd.DatetimeIndex(wide.index, name="date")
    wide.columns.name = None
    if symbols is not None:
        wide = wide.reindex(columns=list(symbols))
    return wide.sort_index()


def load_fields(
    conn: sa.Connection | sa.Engine,
    fields: Sequence[str],
    symbols: Sequence[str] | None = None,
    start: date | None = None,
    end: date | None = None,
    adjustment: str = "all",
) -> dict[str, pd.DataFrame]:
    """Several wide tables (dates x symbols) from one query: field name -> table.

    Same conventions as `load_prices`; every table shares one date index.
    """
    bad = [f for f in fields if f not in FIELDS]
    if bad or not fields:
        raise ValueError(f"fields must be a non-empty subset of {FIELDS}, got {list(fields)}")
    if adjustment not in ("raw", "all"):
        raise ValueError(f"adjustment must be 'raw' or 'all', got {adjustment!r}")
    cols = ", ".join(fields)
    sql = f"SELECT date, symbol, {cols} FROM daily_bars WHERE adjustment = :adj"
    params: dict = {"adj": adjustment}
    if symbols is not None:
        sql += " AND symbol = ANY(:symbols)"
        params["symbols"] = list(symbols)
    if start is not None:
        sql += " AND date >= :start"
        params["start"] = start
    if end is not None:
        sql += " AND date <= :end"
        params["end"] = end
    long = pd.read_sql(sa.text(sql), conn, params=params)
    out = {}
    for f in fields:
        if long.empty:
            out[f] = pd.DataFrame(columns=list(symbols or []), dtype=float)
            continue
        wide = long.pivot(index="date", columns="symbol", values=f).astype(float)
        wide.index = pd.DatetimeIndex(wide.index, name="date")
        wide.columns.name = None
        if symbols is not None:
            wide = wide.reindex(columns=list(symbols))
        out[f] = wide.sort_index()
    return out


def load_membership(conn: sa.Connection | sa.Engine, since: date | None = None) -> pd.DataFrame:
    """S&P 500 membership periods (symbol, start_date, end_date, name), [start, end).

    `since` keeps only periods still open on or after that date. Dates are
    `datetime.date`, None for open ends.
    """
    sql = "SELECT symbol, start_date, end_date, name FROM sp500_membership"
    params: dict = {}
    if since is not None:
        sql += " WHERE end_date IS NULL OR end_date > :since"
        params["since"] = since
    df = pd.read_sql(sa.text(sql + " ORDER BY symbol, start_date"), conn, params=params)
    for col in ("start_date", "end_date"):
        df[col] = df[col].astype(object).where(df[col].notna(), None)
    return df
