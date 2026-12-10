"""Score out-of-sample predictions three ways, from purest to most practical.

1. Information coefficient (IC): Spearman correlation between the prediction
   and the target across stocks, each week. Reported as mean, t-stat, hit rate
   and by year. Weekly ICs of 4-week targets overlap, so the t-stat uses
   Newey-West standard errors with `horizon - 1` lags.
2. Decile returns: each week, sort stocks into 10 groups by prediction and
   average their forward returns; the top-minus-bottom spread is what a
   long-short version would earn per holding period, before costs.
3. A tradable portfolio: hold the top N by prediction, equal weight, through
   the backtest engine with costs and delisting returns. Weekly signals with a
   4-week target are traded as 4 staggered books, each held 4 weeks: each week
   the newest book replaces the oldest, so the result doesn't depend on which
   week happens to be the rebalance week.
"""

import math

import numpy as np
import pandas as pd


def ic_by_date(preds: pd.DataFrame, pred: str = "pred", target: str = "target") -> pd.Series:
    """Spearman correlation of pred and target across stocks, one value per date."""
    ranked = preds[["date"]].copy()
    g = preds.groupby("date")
    ranked["p"] = g[pred].rank()
    ranked["t"] = g[target].rank()
    ic = ranked.groupby("date").apply(lambda x: x["p"].corr(x["t"]), include_groups=False)
    return ic.rename("ic").astype(float)


def newey_west_se(x: pd.Series, lags: int) -> float:
    """Standard error of the mean of x allowing for autocorrelation up to `lags`."""
    v = x.dropna().to_numpy(dtype=float)
    n = len(v)
    d = v - v.mean()
    var = d @ d / n
    for k in range(1, min(lags, n - 1) + 1):
        var += 2 * (1 - k / (lags + 1)) * (d[k:] @ d[:-k]) / n
    return math.sqrt(max(var, 0.0) / n)


def ic_summary(ic: pd.Series, horizon: int = 4) -> dict:
    ic = ic.dropna()
    se = newey_west_se(ic, horizon - 1)
    by_year = ic.groupby(pd.DatetimeIndex(ic.index).year).mean()
    return {
        "ic_mean": float(ic.mean()),
        "ic_std": float(ic.std()),
        "ic_t": float(ic.mean() / se) if se > 0 else float("nan"),
        "ic_hit_rate": float((ic > 0).mean()),
        "weeks": int(len(ic)),
        "ic_by_year": {int(y): float(v) for y, v in by_year.items()},
    }


def decile_returns(preds: pd.DataFrame, n: int = 10, ret: str = "fwd_ret") -> pd.Series:
    """Mean forward return per prediction decile (1 = lowest), averaged across dates."""
    d = preds[["date", ret]].copy()
    pct = preds.groupby("date")["pred"].rank(pct=True, method="first")
    d["decile"] = np.ceil(pct * n).clip(1, n).astype(int)
    per_date = d.groupby(["date", "decile"])[ret].mean().unstack()
    return per_date.mean().rename("mean_fwd_ret")


def prediction_weights(
    preds: pd.DataFrame, top_n: int = 50, holding_weeks: int = 4
) -> pd.DataFrame:
    """Target weights (signal dates x symbols): the average of the last `holding_weeks` top-N books.

    Each week's book is the top `top_n` stocks by prediction at 1/top_n each.
    Before `holding_weeks` books exist, the books so far are averaged (fully
    invested from the first week).
    """
    rank = preds.groupby("date")["pred"].rank(ascending=False, method="first")
    picks = preds.loc[rank <= top_n, ["date", "symbol"]]
    books = pd.crosstab(picks["date"], picks["symbol"]).astype(float) / top_n
    books = books.sort_index()
    weights = books.rolling(holding_weeks, min_periods=1).mean()
    weights.index = pd.DatetimeIndex(weights.index, name="date")
    weights.columns.name = None
    return weights


def permutation_importance(model, X: pd.DataFrame, y: pd.Series, seed: int = 0) -> pd.Series:
    """IC lost when each feature is shuffled across stocks within each week (higher = matters more).

    X is indexed by date, as models receive it. Shuffling within a week keeps the
    feature's weekly distribution (and market-wide features unchanged, so their
    importance is 0 by construction: they only matter through interactions,
    which a within-week shuffle of a constant can't break).
    """
    rng = np.random.default_rng(seed)
    dates = pd.DatetimeIndex(X.index)
    frame = pd.DataFrame({"date": dates, "target": np.asarray(y, dtype=float)})

    def ic(pred):
        return float(ic_by_date(frame.assign(pred=pred)).mean())

    base = ic(model.predict(X))
    groups = [np.flatnonzero(dates == d) for d in dates.unique()]
    out = {}
    for col in X.columns:
        Xp = X.copy()
        values = Xp[col].to_numpy(copy=True)
        for idx in groups:
            values[idx] = values[rng.permutation(idx)]
        Xp[col] = values
        out[col] = base - ic(model.predict(Xp))
    return pd.Series(out, name="ic_drop").sort_values(ascending=False)
