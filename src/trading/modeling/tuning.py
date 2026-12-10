"""Hyperparameter tuning inside a fold, by inner walk-forward splits.

`TunedModel` gets only the outer fold's training rows (X indexed by date, y).
For each of their last `n_years` calendar years it trains on the earlier rows
(dropping the `horizon + 1` weeks before the inner validation year, so no
training target overlaps it) and scores each candidate by mean weekly rank IC
on that year. The best candidate is refit on all the training rows.

The outer validation year is never seen, so its score stays out of sample.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

from trading.modeling.evaluate import ic_by_date


def weekly_ic(dates: pd.Index, pred: np.ndarray, y: pd.Series | np.ndarray) -> float:
    frame = pd.DataFrame({"date": np.asarray(dates), "pred": pred, "target": np.asarray(y)})
    return float(ic_by_date(frame).mean())


def inner_folds(
    dates: pd.DatetimeIndex, n_years: int = 2, horizon: int = 4
) -> list[tuple[np.ndarray, np.ndarray]]:
    """(train, valid) boolean masks for the last `n_years` years of `dates`."""
    years = dates.year
    last = int(years.max())
    out = []
    for year in range(last - n_years + 1, last + 1):
        valid = np.asarray(years == year)
        if not valid.any():
            continue
        start = dates[valid].min()
        train = np.asarray(dates < start - pd.Timedelta(weeks=horizon + 1))
        if train.any():
            out.append((train, valid))
    return out


class TunedModel:
    """Choose among candidate models by inner walk-forward IC, then refit the best."""

    def __init__(
        self,
        build: Callable[..., object],
        grid: list[dict],
        n_years: int = 2,
        horizon: int = 4,
        label: str = "",
    ):
        if not grid:
            raise ValueError("grid must have at least one candidate")
        self.build, self.grid = build, grid
        self.n_years, self.horizon, self.label = n_years, horizon, label
        self.best: dict | None = None
        self.scores: list[tuple[dict, float]] = []
        self.model = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "TunedModel":
        dates = pd.DatetimeIndex(X.index)
        y = pd.Series(np.asarray(y, dtype=float), index=X.index)
        folds = inner_folds(dates, self.n_years, self.horizon)
        self.scores = []
        if len(self.grid) == 1 or not folds:
            self.best = self.grid[0]
        else:
            for params in self.grid:
                ics = []
                for tr, va in folds:
                    m = self.build(**params).fit(X[tr], y[tr])
                    ics.append(weekly_ic(dates[va], m.predict(X[va]), y[va]))
                self.scores.append((params, float(np.mean(ics))))
            self.best = max(self.scores, key=lambda s: s[1])[0]
        self.model = self.build(**self.best).fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X)

    def __repr__(self) -> str:
        return f"{self.label or 'Tuned'}(best={self.best}; {self.model!r})"
