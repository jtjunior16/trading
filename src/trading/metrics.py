"""Performance metrics for daily equity curves and returns."""

import numpy as np
import pandas as pd

from trading.backtest import BacktestResult

TRADING_DAYS = 252


def cagr(equity: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Compound annual growth rate, from the first to the last value."""
    years = (len(equity) - 1) / periods_per_year
    if years <= 0 or equity.iloc[0] <= 0:
        return float("nan")
    return float((equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1)


def annual_volatility(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    return float(returns.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Annualized Sharpe ratio with a 0% risk-free rate."""
    sd = returns.std(ddof=1)
    if not sd or np.isnan(sd):
        return float("nan")
    return float(returns.mean() / sd * np.sqrt(periods_per_year))


def drawdown(equity: pd.Series) -> pd.Series:
    """Fall from the running peak at each date (0 at a new high, negative below it)."""
    return equity / equity.cummax() - 1.0


def max_drawdown(equity: pd.Series) -> float:
    return float(drawdown(equity).min())


def summarize(result: BacktestResult, start=None) -> dict:
    """Headline metrics for a backtest, optionally from `start` (e.g. the first trade)."""
    eq = result.equity.loc[start:] if start is not None else result.equity
    rets = eq.pct_change().dropna()
    years = (len(eq) - 1) / TRADING_DAYS
    c, mdd = cagr(eq), max_drawdown(eq)
    invested = result.weights.loc[eq.index].sum(axis=1)
    return {
        "start": eq.index[0].date(),
        "end": eq.index[-1].date(),
        "total_return": float(eq.iloc[-1] / eq.iloc[0] - 1),
        "cagr": c,
        "volatility": annual_volatility(rets),
        "sharpe": sharpe(rets),
        "max_drawdown": mdd,
        "calmar": c / abs(mdd) if mdd < 0 else float("nan"),
        "annual_turnover": float(result.turnover.loc[eq.index].sum() / years)
        if years > 0
        else float("nan"),
        "pct_invested": float(invested.mean()),
    }
