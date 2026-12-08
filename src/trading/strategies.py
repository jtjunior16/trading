"""Baseline strategies: functions from a price table to target weights.

Each strategy takes `prices` (dates x symbols, adjusted closes, NaN where no
bar) and returns target weights for `run_backtest`: one row per signal date,
rows summing to at most 1, the rest in cash. A strategy only looks at prices up
to and including each signal date; the engine trades the signal one day later.
Rows before a strategy has enough history (warm-up) are all zero (cash).

Stock-level strategies take an optional `tradable` table (dates x symbols,
True where the symbol is in the universe that day, e.g. S&P 500 membership from
`trading.sp500.membership_mask`). A symbol is eligible on a signal date only if
it is tradable and has a price that day, so the portfolio never picks a stock
before it joined the index or after its history ended.
"""

import pandas as pd

from trading.backtest import resample_signals


def buy_and_hold(prices: pd.DataFrame, symbol: str = "SPY") -> pd.DataFrame:
    """Buy `symbol` on its first priced day and never trade again."""
    first = prices[symbol].first_valid_index()
    return pd.DataFrame({symbol: [1.0]}, index=pd.DatetimeIndex([first], name=prices.index.name))


def fixed_mix(
    prices: pd.DataFrame, weights: dict[str, float], rebalance: str = "ME"
) -> pd.DataFrame:
    """Hold fixed weights, rebalanced back to target each period (e.g. 60/40 monthly).

    Starts once every symbol has a price.
    """
    if sum(weights.values()) > 1 + 1e-9:
        raise ValueError(f"weights sum to more than 1: {weights}")
    cols = list(weights)
    ready = prices[cols].notna().all(axis=1).cummax()
    target = pd.DataFrame(weights, index=prices.index)[cols].where(ready, 0.0)
    return resample_signals(target, rebalance)


def trend(
    prices: pd.DataFrame,
    symbol: str = "SPY",
    window: int = 200,
    fallback: str | None = "SHY",
    rebalance: str = "ME",
) -> pd.DataFrame:
    """Hold `symbol` while its close is above its `window`-day average, else `fallback`.

    `fallback=None` means cash. Checked at each `rebalance` date (the last trading
    day of the period by default), so a month's position follows that day's close.
    """
    px = prices[symbol]
    sma = px.rolling(window, min_periods=window).mean()
    on = px > sma
    cols = [symbol] + ([fallback] if fallback else [])
    target = pd.DataFrame(0.0, index=prices.index, columns=cols)
    ready = sma.notna()
    target.loc[ready & on, symbol] = 1.0
    if fallback:
        target.loc[ready & ~on & prices[fallback].notna(), fallback] = 1.0
    return resample_signals(target, rebalance)


def eligible(
    prices: pd.DataFrame, symbols: list[str] | None = None, tradable: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Boolean table (dates x symbols): priced that day and, if given, tradable that day."""
    cols = list(prices.columns) if symbols is None else list(symbols)
    ok = prices[cols].notna()
    if tradable is not None:
        mask = tradable.reindex(index=prices.index, columns=cols)
        ok &= mask.fillna(False).astype(bool)
    return ok


def equal_weight(
    prices: pd.DataFrame,
    symbols: list[str] | None = None,
    tradable: pd.DataFrame | None = None,
    rebalance: str = "ME",
) -> pd.DataFrame:
    """Equal-weight every eligible symbol, reset at each `rebalance` date.

    With S&P 500 membership as `tradable` this is a point-in-time equal-weight
    index (like RSP, which rebalances quarterly).
    """
    ok = resample_signals(eligible(prices, symbols, tradable), rebalance).astype(float)
    count = ok.sum(axis=1)
    return ok.div(count.where(count > 0), axis=0).fillna(0.0)


def momentum_scores(prices: pd.DataFrame, lookback: int = 252, skip: int = 21) -> pd.DataFrame:
    """Return from `lookback` days ago to `skip` days ago (12-1 month momentum by default)."""
    return prices.shift(skip) / prices.shift(lookback) - 1


def top_momentum(
    prices: pd.DataFrame,
    symbols: list[str] | None = None,
    lookback: int = 252,
    skip: int = 21,
    top: int = 3,
    rebalance: str = "ME",
    tradable: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Equal-weight the `top` symbols by momentum at each rebalance date.

    Symbols without a full lookback (e.g. a fund launched later) are left out
    until they have one, as are symbols not eligible that day (see the module
    docstring). Fewer than `top` eligible symbols means cash, not
    concentration: each holding stays at 1/top.
    """
    cols = list(prices.columns) if symbols is None else list(symbols)
    scores = momentum_scores(prices[cols], lookback, skip)
    scores = scores.where(eligible(prices, cols, tradable))
    scores = resample_signals(scores, rebalance)
    ranks = scores.rank(axis=1, ascending=False, method="first")
    return (ranks <= top).astype(float) / top
