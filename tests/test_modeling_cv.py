"""Walk-forward splits: ordered, purged, dates whole, test rows never used."""

import numpy as np
import pandas as pd
import pytest

from trading.modeling.cv import inner_splits, walk_forward_splits


def weekly_dataset(start="2016-01-08", end="2025-06-27", stocks=3, test_start="2025-01-01"):
    weeks = pd.date_range(start, end, freq="W-FRI")
    rows = [(w, f"S{i}") for w in weeks for i in range(stocks)]
    df = pd.DataFrame(rows, columns=["date", "symbol"])
    df["target_end"] = df["date"] + pd.Timedelta(weeks=4, days=1)
    ts = pd.Timestamp(test_start)
    df["split"] = np.where(df.date >= ts, "test", np.where(df.target_end >= ts, "gap", "train"))
    return df


def test_one_fold_per_year_in_time_order():
    df = weekly_dataset()
    folds = walk_forward_splits(df, first_valid_year=2019)
    assert [f.name for f in folds] == ["2019", "2020", "2021", "2022", "2023", "2024"]
    for f in folds:
        tr, va = df.iloc[f.train], df.iloc[f.valid]
        assert (va.date.dt.year == int(f.name)).all()
        assert tr.date.max() < va.date.min()
        assert len(np.intersect1d(f.train, f.valid)) == 0
    sizes = [len(f.train) for f in folds]
    assert sizes == sorted(sizes)  # expanding


def test_purge_drops_training_rows_whose_target_reaches_validation():
    df = weekly_dataset()
    for f in walk_forward_splits(df):
        tr, va = df.iloc[f.train], df.iloc[f.valid]
        assert (tr.target_end < va.date.min()).all()
        # Only rows overlapping the validation period are dropped: about 4 weeks' worth.
        before = df[(df.split == "train") & (df.date < va.date.min())]
        dropped_weeks = before.date.nunique() - tr.date.nunique()
        assert 3 <= dropped_weeks <= 5


def test_embargo_drops_more_weeks():
    df = weekly_dataset()
    plain = walk_forward_splits(df)[0]
    emb = walk_forward_splits(df, embargo_weeks=8)[0]
    weeks = lambda f: df.iloc[f.train].date.nunique()  # noqa: E731
    assert weeks(plain) - weeks(emb) == 8


def test_gap_and_test_rows_never_appear():
    df = weekly_dataset()
    used = np.concatenate([np.r_[f.train, f.valid] for f in walk_forward_splits(df)])
    assert set(df.iloc[used].split) == {"train"}
    assert df.iloc[used].date.max() < pd.Timestamp("2025-01-01")


def test_dates_stay_whole():
    df = weekly_dataset(stocks=5)
    for f in walk_forward_splits(df):
        for idx in (f.train, f.valid):
            counts = df.iloc[idx].groupby("date").size()
            assert (counts == 5).all()


def test_rolling_window_limits_training_history():
    df = weekly_dataset()
    folds = walk_forward_splits(df, window="rolling", rolling_years=2)
    for f in folds:
        tr, va = df.iloc[f.train], df.iloc[f.valid]
        assert tr.date.min() >= va.date.min() - pd.DateOffset(years=2)
    with pytest.raises(ValueError, match="rolling_years"):
        walk_forward_splits(df, window="rolling")
    with pytest.raises(ValueError, match="window"):
        walk_forward_splits(df, window="kfold")


def test_inner_splits_stay_inside_the_outer_training_rows():
    df = weekly_dataset()
    outer = walk_forward_splits(df)[-1]  # validates 2024
    inner = inner_splits(df, outer, n_years=2)
    assert [f.name for f in inner] == ["2022", "2023"]
    for f in inner:
        assert set(f.train) <= set(outer.train) and set(f.valid) <= set(outer.train)
        assert (df.iloc[f.train].target_end < df.iloc[f.valid].date.min()).all()


def test_missing_columns_raise():
    with pytest.raises(ValueError, match="missing columns"):
        walk_forward_splits(pd.DataFrame({"date": []}))
