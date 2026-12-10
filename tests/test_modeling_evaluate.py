"""IC, decile returns, prediction weights, and the cross-validation loop end to end."""

import numpy as np
import pandas as pd
import pytest

from trading.modeling.cv import walk_forward_splits
from trading.modeling.evaluate import (
    decile_returns,
    ic_by_date,
    ic_summary,
    newey_west_se,
    prediction_weights,
)
from trading.modeling.models import FeatureModel, cross_validate, make_model


def preds_frame(n_dates=20, n_stocks=50, signal=1.0, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2019-01-04", periods=n_dates, freq="W-FRI")
    rows = []
    for d in dates:
        p = rng.normal(size=n_stocks)
        r = signal * p * 0.01 + rng.normal(scale=0.05, size=n_stocks)
        rows += [(d, f"S{i:02d}", p[i], r[i]) for i in range(n_stocks)]
    df = pd.DataFrame(rows, columns=["date", "symbol", "pred", "fwd_ret"])
    df["target"] = df.groupby("date")["fwd_ret"].rank(pct=True) - 0.5
    return df


def test_ic_is_one_for_a_perfect_prediction_and_minus_one_reversed():
    df = preds_frame()
    df["pred"] = df["fwd_ret"]
    assert ic_by_date(df).round(12).eq(1).all()
    df["pred"] = -df["fwd_ret"]
    assert ic_by_date(df).round(12).eq(-1).all()


def test_ic_summary_fields():
    ic = pd.Series(
        [0.05, 0.02, -0.01, 0.04],
        index=pd.to_datetime(["2019-01-04", "2019-06-07", "2020-01-03", "2020-06-05"]),
    )
    s = ic_summary(ic, horizon=1)
    assert s["ic_mean"] == pytest.approx(0.025)
    assert s["ic_hit_rate"] == 0.75 and s["weeks"] == 4
    assert s["ic_by_year"] == {2019: pytest.approx(0.035), 2020: pytest.approx(0.015)}


def test_newey_west_widens_for_autocorrelated_series():
    rng = np.random.default_rng(0)
    e = rng.normal(size=2000)
    smooth = pd.Series(np.convolve(e, np.ones(4) / 4, mode="valid"))  # overlapping, like 4w targets
    assert newey_west_se(smooth, 3) > 1.5 * newey_west_se(smooth, 0)
    assert newey_west_se(smooth, 0) == pytest.approx(smooth.std(ddof=0) / np.sqrt(len(smooth)))


def test_deciles_rise_with_a_real_signal():
    d = decile_returns(preds_frame(n_dates=60, n_stocks=200, signal=3.0))
    assert list(d.index) == list(range(1, 11))
    assert d.iloc[-1] > d.iloc[0]
    assert d.corr(pd.Series(range(1, 11), index=d.index)) > 0.8


def test_prediction_weights_average_staggered_books():
    df = preds_frame(n_dates=6, n_stocks=20)
    w = prediction_weights(df, top_n=5, holding_weeks=4)
    assert np.allclose(w.sum(axis=1), 1.0)
    assert (w.max(axis=1) <= 0.2 + 1e-12).all()
    # Week 4 is the mean of the first four books.
    books = []
    for d in w.index[:4]:
        top = df[df.date == d].nlargest(5, "pred")["symbol"]
        books.append(pd.Series(0.2, index=top))
    expected = pd.concat(books, axis=1).fillna(0).sum(axis=1) / 4
    got = w.loc[w.index[3]]
    assert got[got > 0].sort_index().round(12).equals(expected.sort_index().round(12))


def test_feature_model_and_spec_parsing():
    X = pd.DataFrame({"a": [1.0, 2.0], "b": [0.0, 1.0]})
    assert FeatureModel("a").fit(X, None).predict(X).tolist() == [1.0, 2.0]
    assert make_model("feature:a:-1")().predict(X).tolist() == [-1.0, -2.0]
    with pytest.raises(KeyError):
        FeatureModel("zz").fit(X, None)
    with pytest.raises(ValueError, match="unknown model spec"):
        make_model("xgboost")
    with pytest.raises(ValueError, match="sign"):
        FeatureModel("a", 2)


def test_planted_signal_is_recovered_out_of_sample():
    """A feature that drives next returns must score a positive IC; noise must not."""
    rng = np.random.default_rng(3)
    weeks = pd.date_range("2016-01-08", "2024-11-29", freq="W-FRI")
    n = 60
    rows = []
    for w in weeks:
        sig, noise = rng.normal(size=n), rng.normal(size=n)
        ret = 0.02 * sig + rng.normal(scale=0.05, size=n)
        rows += [(w, f"S{i}", sig[i], noise[i], ret[i]) for i in range(n)]
    df = pd.DataFrame(rows, columns=["date", "symbol", "sig", "noise", "fwd_ret"])
    df["target"] = df.groupby("date")["fwd_ret"].rank(pct=True) - 0.5
    df["target_end"] = df["date"] + pd.Timedelta(weeks=4, days=1)
    df["split"] = "train"
    folds = walk_forward_splits(df)
    good = ic_summary(ic_by_date(cross_validate(lambda: FeatureModel("sig"), df, ["sig"], folds)))
    bad = ic_summary(
        ic_by_date(cross_validate(lambda: FeatureModel("noise"), df, ["noise"], folds))
    )
    assert good["ic_mean"] > 0.2 and good["ic_t"] > 5
    assert abs(bad["ic_mean"]) < 0.03 and abs(bad["ic_t"]) < 3


def test_cross_validate_predicts_only_validation_rows():
    df = preds_frame(n_dates=300, n_stocks=5)
    df = df.rename(columns={"pred": "f"})
    df["target_end"] = df["date"] + pd.Timedelta(weeks=4, days=1)
    df["split"] = "train"
    folds = walk_forward_splits(df, first_valid_year=2021)
    out = cross_validate(lambda: FeatureModel("f"), df, ["f"], folds)
    assert len(out) == sum(len(f.valid) for f in folds)
    assert out.date.min().year == 2021
    assert list(out.columns) == ["date", "symbol", "fold", "pred", "target", "fwd_ret"]
