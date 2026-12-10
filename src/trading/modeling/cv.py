"""Walk-forward cross-validation for the weekly dataset.

Ordinary k-fold shuffles rows, which lets a model train on the future and on
near-copies of validation rows (4-week targets overlap week to week). Here:

- Folds move forward in time: validate on one calendar year, train only on
  earlier rows (expanding window, or the last `rolling_years` years).
- Purge: a training row is dropped if its target ends on or after the first
  validation date, so no training label overlaps the validation period. With
  4-week targets that drops the last ~4 weeks before each validation year.
  `embargo_weeks` drops that many more weeks on top.
- Dates stay whole: every stock on a date is in the same fold.
- Only `split == "train"` rows are ever used. Gap and test rows (2025 on)
  never appear in any fold.

Splits are positions into the dataset (for `df.iloc`).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

REQUIRED = ("date", "split", "target_end")


@dataclass(frozen=True)
class Fold:
    name: str  # the validation year, e.g. "2019"
    train: np.ndarray  # row positions
    valid: np.ndarray  # row positions

    @property
    def sizes(self) -> tuple[int, int]:
        return len(self.train), len(self.valid)


def _check(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"dataset is missing columns {missing}")


def walk_forward_splits(
    df: pd.DataFrame,
    first_valid_year: int = 2019,
    last_valid_year: int | None = None,
    window: str = "expanding",
    rolling_years: int | None = None,
    embargo_weeks: int = 0,
    rows: np.ndarray | None = None,
) -> list[Fold]:
    """One fold per validation year, from `first_valid_year` to the last training year.

    rows: restrict to these positions (used for inner splits); default all.
    """
    _check(df)
    if window not in ("expanding", "rolling"):
        raise ValueError(f"window must be expanding or rolling, got {window!r}")
    if window == "rolling" and not rolling_years:
        raise ValueError("a rolling window needs rolling_years")
    usable = (df["split"] == "train").to_numpy()
    if rows is not None:
        keep = np.zeros(len(df), dtype=bool)
        keep[rows] = True
        usable = usable & keep  # not &=: to_numpy() may be a read-only view
    dates = pd.DatetimeIndex(df["date"])
    ends = pd.DatetimeIndex(df["target_end"])
    years = dates.year.to_numpy()
    if not usable.any():
        return []
    last = int(years[usable].max()) if last_valid_year is None else last_valid_year
    folds = []
    for year in range(first_valid_year, last + 1):
        valid = usable & (years == year)
        if not valid.any():
            continue
        start = dates[valid].min()
        cutoff = start - pd.Timedelta(weeks=embargo_weeks)
        train = usable & (dates < start) & (ends < cutoff)
        if window == "rolling":
            train &= dates >= start - pd.DateOffset(years=rolling_years)
        if not train.any():
            continue
        folds.append(Fold(str(year), np.flatnonzero(train), np.flatnonzero(valid)))
    return folds


def inner_splits(
    df: pd.DataFrame, fold: Fold, n_years: int = 2, embargo_weeks: int = 0
) -> list[Fold]:
    """Splits inside a fold's training rows, for tuning: validate on its last `n_years` years.

    The outer validation year is never seen, so tuning can't fit it.
    """
    years = pd.DatetimeIndex(df["date"].iloc[fold.train]).year
    last = int(years.max())
    return walk_forward_splits(
        df,
        first_valid_year=last - n_years + 1,
        last_valid_year=last,
        embargo_weeks=embargo_weeks,
        rows=fold.train,
    )
