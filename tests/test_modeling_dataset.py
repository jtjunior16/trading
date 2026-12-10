"""Dataset assembly and the modeling config."""

from datetime import date

import pandas as pd
import pytest

from trading.modeling.dataset import (
    build_dataset,
    load_modeling_config,
    parse_modeling_config,
    split_labels,
)

SECTION = {
    "frequency": "W-FRI",
    "test_start": "2017-06-01",
    "target": {"horizon_weeks": 4, "normalize": "rank"},
    "cross_section": {"winsorize": [0.01, 0.99], "normalize": "zscore"},
    "features": {
        "mom": {"fn": "momentum", "params": {"lookback": [4, 12]}},
        "vol": {"fn": "realized_vol", "params": {"weeks": 4}, "transforms": ["log"]},
        "spy_trend": {"fn": "market_trend", "params": {"symbol": "SPY", "weeks": 10}},
    },
}


def test_project_config_matches_the_agreed_setup():
    cfg = load_modeling_config()
    assert cfg.frequency == "W-FRI"
    assert cfg.horizon == 4
    assert cfg.test_start == date(2025, 1, 1)
    assert cfg.target_normalize == "rank"
    assert len(cfg.features) > 20


def test_split_labels_mark_the_gap_before_the_test_set():
    weeks = pd.DatetimeIndex(["2024-12-06", "2024-12-13", "2025-01-03"])
    ends = pd.Series(pd.to_datetime(["2024-12-30", "2025-01-13", "2025-02-03"]), index=weeks)
    assert split_labels(weeks, ends, date(2025, 1, 1)).tolist() == ["train", "gap", "test"]


@pytest.fixture
def dataset(bars):
    cfg = parse_modeling_config(SECTION)
    return bars.panel(), cfg, build_dataset(bars.panel(), cfg)


def test_dataset_columns_and_rows(dataset):
    panel, cfg, df = dataset
    meta = ["date", "symbol", "split", "target_end", "fwd_ret", "target", "sector"]
    assert list(df.columns[:7]) == meta
    assert list(df.columns[7:]) == ["mom_4", "mom_12", "vol", "spy_trend"]
    assert df["sector"].between(1, 12).all()
    assert not df.duplicated(["date", "symbol"]).any()
    assert df["fwd_ret"].notna().all() and df["target"].notna().all()
    assert df["target"].between(-0.5, 0.5).all()
    assert (df["target_end"] > df["date"]).all()


def test_only_members_on_each_date(dataset, bars):
    panel, _, df = dataset
    tradable = panel.tradable.stack()
    keys = pd.MultiIndex.from_frame(df[["date", "symbol"]])
    assert tradable.reindex(keys).all()
    leave = pd.Timestamp(bars.periods.set_index("symbol").loc["S00", "end_date"])
    assert df.loc[df.symbol == "S00", "date"].max() < leave


def test_splits_are_ordered_in_time(dataset):
    _, cfg, df = dataset
    start = pd.Timestamp(cfg.test_start)
    assert (df.loc[df.split == "test", "date"] >= start).all()
    assert (df.loc[df.split == "train", "target_end"] < start).all()
    gap = df[df.split == "gap"]
    assert len(gap) and (gap["date"] < start).all() and (gap["target_end"] >= start).all()


def test_market_feature_is_the_same_for_every_stock_that_week(dataset):
    _, _, df = dataset
    assert df.groupby("date")["spy_trend"].nunique(dropna=False).max() == 1
