"""Daily, long-only, close-to-close backtest engine.

A strategy produces target weights: one row per signal date, one column per
symbol, each row summing to at most 1 (the rest is cash). The engine:

- Trades each signal one day late: weights decided at the close of day t are
  executed at the close of day t+1, so a strategy can never act on prices it
  could not have seen (no lookahead).
- Lets weights drift with prices between signals.
- Ignores target weight on symbols that are not tradable as of the signal date
  (e.g. not in the index then). That weight stays in cash; it is not spread
  over the other symbols.
- Can only trade a symbol on days it has a price. A held symbol with a gap is
  carried at its last price until it trades again.
- Closes a position when the symbol's price history ends before the backtest
  does (a delisting): the day after its last bar, the position is converted
  to cash at last value x (1 + delisting return).
- Charges `cost_bps` basis points on the value traded.
- Pays nothing on cash.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

DEFAULT_DELIST_RETURN = -0.30
_TOL = 1e-9


@dataclass(frozen=True)
class BacktestResult:
    equity: pd.Series  # portfolio value at each close, starting at 1.0
    returns: pd.Series  # daily portfolio returns
    weights: pd.DataFrame  # weights held after each close's trades
    turnover: pd.Series  # value traded each day, as a fraction of equity
    costs: pd.Series  # trading costs each day, as a fraction of equity
    delistings: pd.DataFrame  # one row per position closed by a delisting


def resample_signals(weights: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Keep only the last row of `weights` in each period ("W", "ME", "QE", ...).

    Use this to turn a daily target into a weekly/monthly rebalance schedule.
    """
    periods = weights.index.to_period(freq.removesuffix("E") if freq.endswith("E") else freq)
    return weights.groupby(periods).tail(1)


def run_backtest(
    prices: pd.DataFrame,
    weights: pd.DataFrame,
    *,
    tradable: pd.DataFrame | None = None,
    delist_returns: pd.Series | dict | None = None,
    default_delist_return: float = DEFAULT_DELIST_RETURN,
    cost_bps: float = 5.0,
) -> BacktestResult:
    """Simulate holding `weights` on `prices`.

    prices: wide table (dates x symbols) of adjusted closes, NaN where no bar.
    weights: target weights indexed by signal date; every row is a rebalance.
        Columns must be a subset of `prices` columns. NaN means 0.
    tradable: optional boolean table (dates x symbols), True where a symbol may
        be bought as of that date. Missing dates/symbols count as not tradable.
    delist_returns: per-symbol return applied when a held symbol's history ends
        early (e.g. the cash-merger premium, or -1.0 for a worthless removal).
    default_delist_return: used for symbols not in `delist_returns`.
    """
    prices = prices.sort_index()
    dates = prices.index
    symbols = list(prices.columns)
    _validate(prices, weights)

    target = weights.reindex(columns=symbols).fillna(0.0)
    if tradable is not None:
        mask = tradable.reindex(index=target.index, columns=symbols)
        target = target.where(mask.fillna(False).astype(bool), 0.0)
    # Signal on dates[i-1] executes on dates[i]. Signals on non-trading dates
    # execute on the next trading day.
    exec_pos = dates.searchsorted(target.index, side="right")
    signals = {}
    for pos, row in zip(exec_pos, target.to_numpy(), strict=True):
        if pos < len(dates):
            signals[pos] = row  # a later signal for the same day wins

    px = prices.to_numpy(dtype=float)
    has_px = ~np.isnan(px)
    filled = prices.ffill().to_numpy(dtype=float)
    last_bar = np.where(has_px.any(axis=0), len(dates) - 1 - has_px[::-1].argmax(axis=0), -1)
    delisted_on = np.where(last_bar < len(dates) - 1, last_bar + 1, -1)  # day the exit happens
    delist_r = pd.Series(delist_returns if delist_returns is not None else {}, dtype=float)
    delist_r = delist_r.reindex(symbols)
    delist_r = delist_r.fillna(default_delist_return).to_numpy()

    n, m = px.shape
    hold = np.zeros(m)  # value held in each symbol
    cash = 1.0
    equity = np.empty(n)
    held_w = np.zeros((n, m))
    turnover = np.zeros(n)
    costs = np.zeros(n)
    events = []

    for i in range(n):
        # 1. Mark to market (a gap day has a 0% return; the move lands when it trades).
        if i > 0:
            with np.errstate(invalid="ignore", divide="ignore"):
                r = filled[i] / filled[i - 1] - 1.0
            hold *= 1.0 + np.nan_to_num(r)

        # 2. Delistings: positions whose history ended yesterday become cash.
        for j in np.flatnonzero((delisted_on == i) & (hold != 0)):
            proceeds = hold[j] * (1.0 + delist_r[j])
            events.append((dates[i], symbols[j], hold[j], delist_r[j], proceeds))
            cash += proceeds
            hold[j] = 0.0

        # 3. Trade toward the signal, only in symbols with a price today.
        if i in signals:
            eq = cash + hold.sum()
            can = has_px[i]
            want = np.where(can, signals[i] * eq, 0.0)
            stuck = np.where(can, 0.0, hold)  # can't trade these today: keep them
            room = eq - stuck.sum()
            if want.sum() > room + _TOL:
                want *= room / want.sum()
            new_hold = np.where(can, want, hold)
            traded = np.abs(new_hold - hold).sum()
            cost = traded * cost_bps / 10_000
            cash = eq - new_hold.sum() - cost
            hold = new_hold
            turnover[i] = traded / eq if eq else 0.0
            costs[i] = cost / eq if eq else 0.0

        equity[i] = cash + hold.sum()
        held_w[i] = hold / equity[i] if equity[i] else 0.0

    eq_s = pd.Series(equity, index=dates, name="equity")
    return BacktestResult(
        equity=eq_s,
        returns=eq_s.pct_change().fillna(0.0).rename("returns"),
        weights=pd.DataFrame(held_w, index=dates, columns=symbols),
        turnover=pd.Series(turnover, index=dates, name="turnover"),
        costs=pd.Series(costs, index=dates, name="costs"),
        delistings=pd.DataFrame(
            events, columns=["date", "symbol", "value", "delist_return", "proceeds"]
        ),
    )


def _validate(prices: pd.DataFrame, weights: pd.DataFrame) -> None:
    if not prices.index.is_unique:
        raise ValueError("prices index has duplicate dates")
    extra = set(weights.columns) - set(prices.columns)
    if extra:
        raise ValueError(f"weights has symbols with no prices: {sorted(extra)}")
    w = weights.fillna(0.0)
    if (w < -_TOL).to_numpy().any():
        raise ValueError("weights must be >= 0 (long-only engine)")
    over = w.sum(axis=1) > 1.0 + 1e-6
    if over.any():
        raise ValueError(f"weights sum to more than 1 on {over.sum()} dates (no leverage)")
