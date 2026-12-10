"""Feature screen, clustering, VIF, the composite model, and decay horizons."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from trading.modeling.cv import walk_forward_splits
from trading.modeling.dataset import build_dataset, feature_columns, parse_modeling_config
from trading.modeling.models import CompositeModel, cross_validate, make_model
from trading.modeling.screen import (
    greedy_clusters,
    ic_table,
    rank_correlation,
    stock_features,
    summarize_ics,
    vif,
)


def planted(n_weeks=300, n=80, seed=0):
    """good drives returns, good_copy ~ good, bad_sign drives them negatively, noise doesn't."""
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2016-01-08", periods=n_weeks, freq="W-FRI")
    rows = []
    for w in weeks:
        good, neg, noise = rng.normal(size=(3, n))
        copy = good + 0.2 * rng.normal(size=n)
        ret = 0.02 * good - 0.02 * neg + rng.normal(scale=0.05, size=n)
        mkt = rng.normal()
        rows += [(w, f"S{i}", good[i], copy[i], neg[i], noise[i], mkt, ret[i]) for i in range(n)]
    cols = ["date", "symbol", "good", "good_copy", "bad_sign", "noise", "mkt", "fwd_ret"]
    df = pd.DataFrame(rows, columns=cols)
    df["target"] = df.groupby("date")["fwd_ret"].rank(pct=True) - 0.5
    df["target_end"] = df["date"] + pd.Timedelta(weeks=4, days=1)
    df["split"] = "train"
    return df


FEATS = ["good", "good_copy", "bad_sign", "noise"]


def test_ic_table_matches_a_direct_spearman():
    df = planted(n_weeks=5)
    ics = ic_table(df, FEATS)
    d0 = df[df.date == df.date.iloc[0]]
    direct = d0["good"].rank().corr(d0["target"].rank())
    assert ics["good"].iloc[0] == pytest.approx(direct)


def test_ic_table_ignores_missing_values_pairwise():
    df = planted(n_weeks=3)
    df.loc[df.index[::3], "good"] = np.nan
    ics = ic_table(df, ["good"])
    d0 = df[df.date == df.date.iloc[0]].dropna(subset=["good"])
    assert ics["good"].iloc[0] == pytest.approx(d0["good"].rank().corr(d0["target"].rank()))


def test_summary_signs_and_strength():
    table = summarize_ics(ic_table(planted(), FEATS))
    assert table.loc["good", "ic_t"] > 5 and table.loc["bad_sign", "ic_t"] < -5
    assert abs(table.loc["noise", "ic_t"]) < 3
    assert {"2016", "2017"} <= set(table.columns)


def test_market_features_are_left_out():
    assert stock_features(planted(n_weeks=5), [*FEATS, "mkt"]) == FEATS


def test_clusters_keep_the_strongest_of_correlated_features():
    df = planted()
    corr = rank_correlation(df, FEATS)
    assert corr.loc["good", "good_copy"] > 0.9 and abs(corr.loc["good", "noise"]) < 0.1
    strength = pd.Series({"good": 9.0, "good_copy": 8.0, "bad_sign": 7.0, "noise": 0.5})
    clusters = greedy_clusters(strength, corr, 0.7)
    assert clusters[0] == ("good", ["good_copy"])
    assert [c[0] for c in clusters] == ["good", "bad_sign", "noise"]


def test_vif_is_high_for_near_duplicates_only():
    v = vif(rank_correlation(planted(), FEATS))
    assert v["good"] > 10 and v["good_copy"] > 10
    assert v["noise"] < 1.2 and v["bad_sign"] < 1.2


def test_composite_selects_signs_and_drops_duplicates_and_noise():
    df = planted()
    X = df[[*FEATS, "mkt"]].set_axis(pd.DatetimeIndex(df["date"]), axis=0)
    m = CompositeModel(min_t=3).fit(X, df["target"])
    assert m.weights == {"good": 1.0, "bad_sign": -1.0}
    pred = m.predict(X)
    assert pred == pytest.approx((X["good"] - X["bad_sign"]).to_numpy() / 2)


def test_composite_keeps_the_strongest_when_none_pass():
    df = planted()
    X = df[["noise"]].set_axis(pd.DatetimeIndex(df["date"]), axis=0)
    m = CompositeModel(min_t=100).fit(X, df["target"])
    assert list(m.weights) == ["noise"]


def test_composite_selects_inside_each_fold_and_scores_out_of_sample():
    df = planted(n_weeks=470)  # 2016 to 2024
    folds = walk_forward_splits(df)
    preds = cross_validate(make_model("composite:t=3"), df, [*FEATS, "mkt"], folds)
    fitted = preds.attrs["models"]
    assert set(fitted) == {f.name for f in folds}
    assert all(m.weights == {"good": 1.0, "bad_sign": -1.0} for m in fitted.values())


def test_extra_horizons_never_reach_into_the_test_period(bars):
    section = {
        "test_start": "2017-06-01",
        "target": {"horizon_weeks": 4, "extra_horizons": [1, 12]},
        "features": {"mom": {"fn": "momentum", "params": {"lookback": 4}}},
    }
    cfg = parse_modeling_config(section)
    df = build_dataset(bars.panel(), cfg)
    assert {"fwd_ret_1w", "fwd_ret_12w"} <= set(df.columns)
    assert feature_columns(df) == ["mom"]
    start = pd.Timestamp(date(2017, 6, 1))
    pre = df[df.date < start]
    last_weeks = pre.date.drop_duplicates().nlargest(12)
    # 12-week returns of the last pre-test weeks would end after the test start: blank.
    assert pre.loc[pre.date.isin(last_weeks.iloc[:11]), "fwd_ret_12w"].isna().all()
    assert pre.loc[pre.date < last_weeks.min(), "fwd_ret_12w"].notna().mean() > 0.95
    assert df.loc[df.date >= start, "fwd_ret_1w"].notna().any()
