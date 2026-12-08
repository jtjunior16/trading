"""Delisting returns for the backtest engine.

When a held symbol's bars end before the end of the price table, the engine
converts the position to cash at last value x (1 + delisting return). This
module works out that return for each S&P 500 member whose bars end early:

1. still_trading: the bars stop only because the loader keeps 63 sessions after
   a removal (trading.stock_bars.TAIL_SESSIONS). The stock still traded: 0%.
2. Alpaca corporate actions (from mid-2019), matched on the ticker within a
   window around the last bar:
   - cash_merger: cash per share / last close - 1
   - stock_merger, stock_and_cash_merger: (acquirer shares x acquirer close on
     the first day on or after the effective date + cash) / last close - 1,
     when the acquirer's close is known
   - name_change: 0% (the company continues under another ticker)
   - worthless_removal: -100%
   Computed returns outside [-50%, +100%] are treated as bad data and skipped.
3. Wikipedia's removal reason (sp500_changes): receivership or bankruptcy
   -100%; acquisitions, mergers, renames and spin-offs 0% (S&P removes acquired
   companies at the deal close, when the last price is close to the deal value).
4. default: the engine's -30%.

Entries in config.yaml `sp500.delist_returns` override all of the above.
"""

import re
from collections.abc import Callable
from datetime import date, timedelta

import pandas as pd
import sqlalchemy as sa
import yaml

from trading.backtest import DEFAULT_DELIST_RETURN
from trading.config import CONFIG_PATH, load_settings, require_env
from trading.data import load_membership
from trading.stock_bars import TAIL_SESSIONS

FAILURE = re.compile(r"receivership|bankrupt|chapter 11|liquidat", re.I)
CONTINUES = re.compile(
    r"acqui|merge|renam|changed|ticker change|name change|spin|spun|formed|became|private|buyout",
    re.I,
)
ACTION_WINDOW = (timedelta(days=-7), timedelta(days=45))  # process date vs last bar
REASON_WINDOW = timedelta(days=60)  # Wikipedia removal date vs last bar
SANE = (-0.5, 1.0)
OUT_COLUMNS = ["symbol", "last_date", "last_close", "delist_return", "source", "detail"]


def delisting_returns(
    ends: pd.DataFrame,
    actions: pd.DataFrame,
    removals: pd.DataFrame,
    acquirer_close: Callable[[str, date], float | None],
    default: float = DEFAULT_DELIST_RETURN,
    overrides: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Classify each early-ending symbol.

    ends: symbol, last_date, last_close (raw), still_trading (bool).
    actions: corporate_actions rows (type, symbol, new_symbol, cash_rate,
        stock_rate, process_date, effective_date).
    removals: symbol, effective_date, reason (Wikipedia removals).
    acquirer_close: raw close of a ticker on the first trading day on or after
        a date, or None if unknown.
    overrides: symbol -> return, checked first (config.yaml sp500.delist_returns).
    """
    overrides = overrides or {}
    rows = []
    for e in ends.itertuples(index=False):
        if e.symbol in overrides:
            ret, source, detail = float(overrides[e.symbol]), "config", "sp500.delist_returns"
        else:
            ret, source, detail = _classify(e, actions, removals, acquirer_close, default)
        rows.append((e.symbol, e.last_date, e.last_close, ret, source, detail))
    return pd.DataFrame(rows, columns=OUT_COLUMNS)


def _classify(e, actions, removals, acquirer_close, default):
    if e.still_trading:
        return 0.0, "still_trading", "bars capped after removal"
    last = float(e.last_close)
    lo, hi = e.last_date + ACTION_WINDOW[0], e.last_date + ACTION_WINDOW[1]
    mine = actions[
        (actions["symbol"] == e.symbol)
        & (actions["process_date"] >= lo)
        & (actions["process_date"] <= hi)
    ].sort_values("process_date")
    skipped = []
    for a in mine.itertuples(index=False):
        if a.type == "worthless_removal":
            return -1.0, a.type, "worthless removal"
        if a.type == "name_change":
            return 0.0, a.type, f"renamed to {a.new_symbol}"
        cash = float(a.cash_rate) if pd.notna(a.cash_rate) else 0.0
        value, detail = cash, f"{cash:g} cash"
        if a.type != "cash_merger":
            if pd.isna(a.stock_rate) or not a.new_symbol:
                skipped.append(f"{a.type} without stock terms")
                continue
            when = a.effective_date if pd.notna(a.effective_date) else a.process_date
            px = acquirer_close(a.new_symbol, when)
            if px is None:
                skipped.append(f"{a.type}: no price for {a.new_symbol}")
                continue
            value += float(a.stock_rate) * px
            detail = f"{float(a.stock_rate):g} {a.new_symbol} @ {px:g} + {detail}"
        ret = value / last - 1 if last else None
        if ret is None or not SANE[0] <= ret <= SANE[1]:
            skipped.append(f"{a.type} return {ret} out of range")
            continue
        return ret, a.type, detail
    note = f" ({'; '.join(skipped)})" if skipped else ""

    near = removals[
        (removals["symbol"] == e.symbol)
        & (
            (pd.to_datetime(removals["effective_date"]) - pd.Timestamp(e.last_date)).abs()
            <= pd.Timedelta(REASON_WINDOW)
        )
    ]
    for reason in near["reason"].dropna():
        if FAILURE.search(reason):
            return -1.0, "wikipedia_failure", reason + note
        if CONTINUES.search(reason):
            return 0.0, "wikipedia_continues", reason + note
    return default, "default", "no matching action or reason" + note


# ------------------------------------------------------------------ database


def load_delistings(conn: sa.Connection | sa.Engine, since: date | None = None) -> pd.DataFrame:
    """Delisting returns for every member whose bars end before the table's last date."""
    if isinstance(conn, sa.Engine):
        with conn.connect() as c:
            return load_delistings(c, since)
    periods = load_membership(conn, since=since)
    last = pd.read_sql(
        sa.text(
            "SELECT DISTINCT ON (symbol) symbol, date AS last_date, close AS last_close "
            "FROM daily_bars WHERE adjustment = 'raw' ORDER BY symbol, date DESC"
        ),
        conn,
    )
    cal = pd.read_sql(
        sa.text("SELECT DISTINCT date FROM daily_bars WHERE adjustment = 'raw' ORDER BY date"),
        conn,
    )["date"]
    cal = pd.Index(cal)
    ends = last[last["symbol"].isin(periods["symbol"]) & (last["last_date"] < cal.max())]
    end_of = periods.groupby("symbol")["end_date"].agg(
        lambda s: None if s.isna().any() else s.max()
    )
    ends = ends.assign(
        still_trading=[
            end_of.get(s) is not None
            and cal.searchsorted(d) - cal.searchsorted(end_of[s]) >= TAIL_SESSIONS - 1
            for s, d in zip(ends["symbol"], ends["last_date"], strict=True)
        ]
    )
    actions = pd.read_sql(sa.text("SELECT * FROM corporate_actions"), conn)
    removals = pd.read_sql(
        sa.text(
            "SELECT removed_ticker AS symbol, effective_date, reason FROM sp500_changes "
            "WHERE removed_ticker IS NOT NULL"
        ),
        conn,
    )

    def acquirer_close(symbol: str, day: date) -> float | None:
        v = conn.execute(
            sa.text(
                "SELECT close FROM daily_bars WHERE symbol = :s AND adjustment = 'raw' "
                "AND date >= :d ORDER BY date LIMIT 1"
            ),
            {"s": symbol, "d": day},
        ).scalar()
        return float(v) if v is not None else None

    return delisting_returns(ends, actions, removals, acquirer_close, overrides=load_overrides())


def load_overrides() -> dict[str, float]:
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    values = (raw.get("sp500") or {}).get("delist_returns") or {}
    return {str(k).upper(): float(v) for k, v in values.items()}


def delist_return_series(delistings: pd.DataFrame) -> pd.Series:
    """symbol -> return, the shape run_backtest(delist_returns=...) takes."""
    return delistings.set_index("symbol")["delist_return"].astype(float)


def main() -> None:
    """Report: uv run --env-file .env python -m trading.delistings"""
    engine = sa.create_engine(require_env("DATABASE_URL"))
    with engine.connect() as conn:
        d = load_delistings(conn, since=load_settings().start_date)
    print(f"Members whose bars end early: {len(d)}")
    print(d.groupby("source")["delist_return"].agg(["size", "mean"]).round(4).to_string())
    real = d[d["source"] != "still_trading"].sort_values("last_date")
    with pd.option_context("display.width", 250, "display.max_colwidth", 70):
        print(real.round({"delist_return": 4}).to_string(index=False))


if __name__ == "__main__":
    main()
