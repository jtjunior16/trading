"""Baseline strategies: functions from a price table to target weights.

Each strategy takes `prices` (dates x symbols, adjusted closes, NaN where no
bar) and returns target weights for `run_backtest`: one row per signal date,
rows summing to at most 1, the rest in cash. A strategy only looks at prices up
to and including each signal date; the engine trades the signal one day later.
Rows before a strategy has enough history (warm-up) are all zero (cash).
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


def momentum_scores(prices: pd.DataFrame, lookback: int = 252, skip: int = 21) -> pd.DataFrame:
    """Return from `lookback` days ago to `skip` days ago (12-1 month momentum by default)."""
    return prices.shift(skip) / prices.shift(lookback) - 1


def top_momentum(
    prices: pd.DataFrame,
    symbols: list[str],
    lookback: int = 252,
    skip: int = 21,
    top: int = 3,
    rebalance: str = "ME",
) -> pd.DataFrame:
    """Equal-weight the `top` symbols by momentum at each rebalance date.

    Symbols without a full lookback (e.g. a fund launched later) are left out
    until they have one. Fewer than `top` eligible symbols means cash, not
    concentration: each holding stays at 1/top.
    """
    scores = momentum_scores(prices[symbols], lookback, skip)
    scores = resample_signals(scores, rebalance)
    ranks = scores.rank(axis=1, ascending=False, method="first")
    return (ranks <= top).astype(float) / top
