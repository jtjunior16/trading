"""Linear models and inner-fold tuning."""

import numpy as np
import pandas as pd
import pytest

from trading.modeling.cv import walk_forward_splits
from trading.modeling.evaluate import ic_by_date, ic_summary
from trading.modeling.linear import LinearModel, design, tuned_linear
from trading.modeling.models import cross_validate, make_model
from trading.modeling.tuning import TunedModel, inner_folds


def panel(n_weeks=470, n=60, beta=(0.02, -0.01, 0.0), regime=0.0, seed=0):
    """Features a, b, noise drive returns linearly; with `regime`, a's effect scales with m."""
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2016-01-08", periods=n_weeks, freq="W-FRI")
    rows = []
    for w in weeks:
        a, b, c = rng.normal(size=(3, n))
        m = rng.normal()
        ret = (beta[0] + regime * m) * a + beta[1] * b + beta[2] * c
        ret = ret + rng.normal(scale=0.05, size=n)
        rows += [(w, f"S{i}", a[i], b[i], c[i], m, ret[i]) for i in range(n)]
    df = pd.DataFrame(rows, columns=["date", "symbol", "a", "b", "noise", "mkt", "fwd_ret"])
    df["target"] = df.groupby("date")["fwd_ret"].rank(pct=True) - 0.5
    df["target_end"] = df["date"] + pd.Timedelta(weeks=4, days=1)
    df["split"] = "train"
    return df


def X_of(df, cols):
    return df[cols].set_axis(pd.DatetimeIndex(df["date"]), axis=0)


@pytest.mark.parametrize("kind", ["ols", "ridge", "lasso", "enet"])
def test_each_kind_recovers_a_linear_signal(kind):
    df = panel()
    X = X_of(df, ["a", "b", "noise", "mkt"])
    m = LinearModel(kind, alpha=1e-5) if kind in ("lasso", "enet") else LinearModel(kind)
    coef = m.fit(X, df["target"]).coefficients()
    assert list(coef.index) == ["a", "b", "noise"]  # market feature dropped without interactions
    assert coef["a"] > 0 > coef["b"] and abs(coef["noise"]) < abs(coef["b"]) / 3


def test_missing_values_count_as_zero():
    df = panel(n_weeks=60)
    X = X_of(df, ["a", "b"])
    m = LinearModel("ols").fit(X, df["target"])
    Xn = X.copy()
    Xn.iloc[0, 0] = np.nan
    Xz = X.copy()
    Xz.iloc[0, 0] = 0.0
    assert m.predict(Xn)[0] == pytest.approx(m.predict(Xz)[0])


def test_interactions_build_products_and_find_a_regime_effect():
    df = panel(beta=(0.0, 0.0, 0.0), regime=0.02)
    X = X_of(df, ["a", "noise", "mkt"])
    d = design(X, ["a", "noise"], ["mkt"], True)
    assert list(d.columns) == ["a", "noise", "a*mkt", "noise*mkt"]
    assert d["a*mkt"].to_numpy() == pytest.approx((X["a"] * X["mkt"]).to_numpy())
    coef = LinearModel("ols", interactions=True).fit(X, df["target"]).coefficients()
    assert coef["a*mkt"] > 5 * abs(coef["noise*mkt"])


def test_inner_folds_are_purged_and_inside_the_data():
    dates = pd.DatetimeIndex(pd.date_range("2016-01-08", "2020-11-27", freq="W-FRI"))
    folds = inner_folds(dates, n_years=2, horizon=4)
    assert len(folds) == 2
    for tr, va in folds:
        assert dates[tr].max() < dates[va].min() - pd.Timedelta(weeks=5)
    assert {dates[va].year.unique()[0] for _, va in folds} == {2019, 2020}


def test_tuning_picks_light_shrinkage_when_there_is_signal():
    strong = panel(beta=(0.05, -0.03, 0.0), n_weeks=300, seed=2)
    grid = [{"alpha": 1e-6}, {"alpha": 1.0}]  # alpha=1 zeroes every lasso coefficient
    t = TunedModel(lambda **p: LinearModel("lasso", **p), grid)
    t.fit(X_of(strong, ["a", "b", "noise"]), strong["target"])
    assert t.best == {"alpha": 1e-6}
    assert len(t.scores) == 2 and t.scores[0][1] > 0.1


def test_a_single_candidate_skips_the_inner_search():
    df = panel(n_weeks=200)
    t = TunedModel(lambda **p: LinearModel("ols", **p), [{}])
    t.fit(X_of(df, ["a", "b"]), df["target"])
    assert t.best == {} and t.scores == []
    with pytest.raises(ValueError, match="grid"):
        TunedModel(lambda **p: LinearModel("ols"), [])


def test_tuned_linear_cross_validates_out_of_sample():
    df = panel()
    folds = walk_forward_splits(df)
    preds = cross_validate(make_model("ridge"), df, ["a", "b", "noise", "mkt"], folds)
    s = ic_summary(ic_by_date(preds))
    assert s["ic_mean"] > 0.1 and s["ic_t"] > 5
    assert all(m.best is not None for m in preds.attrs["models"].values())
    with pytest.raises(ValueError, match="interactions"):
        make_model("ridge:quadratic")
    assert "interactions" in repr(tuned_linear("ridge", interactions=True))
