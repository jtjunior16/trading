"""Targets: each stock's forward return over the next `horizon` weeks, as the engine would earn it.

A signal on week t's last trading day trades at the next day's close (the
engine's one-day lag) and is held until the next day after week t+horizon's
last trading day, when the next rebalance would trade. So the target for week t
is close[entry] -> close[exit], with entry = day after week t, exit = day after
week t+horizon. This is exactly what a portfolio rebalanced every `horizon`
weeks earns from that stock, before costs.

Like the engine: a gap is carried at the last price; a stock whose history
ends inside the window exits at its last close x (1 + its delisting return,
default -30%). A stock with no price on the entry day gets NaN (it couldn't be
bought).
"""

import numpy as np
import pandas as pd

from trading.backtest import DEFAULT_DELIST_RETURN
from trading.modeling.panel import Panel


def forward_returns(
    panel: Panel,
    horizon: int = 4,
    delist_returns: pd.Series | dict | None = None,
    default_delist_return: float = DEFAULT_DELIST_RETURN,
) -> tuple[pd.DataFrame, pd.Series]:
    """(returns weeks x stocks, exit date per week). Weeks without a full window are NaN / NaT."""
    if horizon < 1:
        raise ValueError(f"horizon must be at least 1 week, got {horizon}")
    daily = panel.daily_close
    dates = daily.index
    n = len(dates)
    week_pos = dates.get_indexer(panel.weeks)
    if (week_pos < 0).any():
        raise ValueError("panel weeks must be dates in the daily index")
    entry = week_pos + 1
    exit_ = np.full(len(week_pos), n)  # n = past the end
    exit_[:-horizon] = week_pos[horizon:] + 1
    ok = exit_ < n

    px = daily.to_numpy(dtype=float)
    filled = daily.ffill().to_numpy(dtype=float)
    has = ~np.isnan(px)
    last_bar = np.where(has.any(axis=0), n - 1 - has[::-1].argmax(axis=0), -1)
    delist = pd.Series(delist_returns if delist_returns is not None else {}, dtype=float)
    delist = delist.reindex(daily.columns).fillna(default_delist_return).to_numpy()

    out = np.full((len(week_pos), px.shape[1]), np.nan)
    rows = np.flatnonzero(ok)
    e, x = entry[rows], exit_[rows]
    entry_px = px[e]
    exit_px = filled[x]
    ended = last_bar[None, :] < x[:, None]
    exit_px = np.where(ended, exit_px * (1 + delist[None, :]), exit_px)
    with np.errstate(invalid="ignore", divide="ignore"):
        out[rows] = exit_px / entry_px - 1
    returns = pd.DataFrame(out, index=panel.weeks, columns=daily.columns)
    ends = pd.Series(pd.NaT, index=panel.weeks, dtype=dates.dtype, name="target_end")
    ends.iloc[rows] = dates[x]
    return returns, ends
