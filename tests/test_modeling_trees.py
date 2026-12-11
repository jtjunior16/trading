"""Tree models and permutation importance."""

import numpy as np
import pandas as pd
import pytest

from trading.modeling.evaluate import permutation_importance
from trading.modeling.linear import LinearModel
from trading.modeling.models import make_model
from trading.modeling.trees import ForestModel, LGBMModel, tuned_tree
from trading.modeling.tuning import weekly_ic


def regime_panel(n_weeks=200, n=60, seed=0):
    """Returns follow `a` when the market feature is up, `-a` when down: an interaction."""
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2016-01-08", periods=n_weeks, freq="W-FRI")
    rows = []
    for w in weeks:
        a, noise = rng.normal(size=(2, n))
        m = rng.choice([-1.0, 1.0])
        ret = 0.03 * np.sign(m) * a + rng.normal(scale=0.05, size=n)
        rows += [(w, a[i], noise[i], m, ret[i]) for i in range(n)]
    df = pd.DataFrame(rows, columns=["date", "a", "noise", "mkt", "fwd_ret"])
    df["target"] = df.groupby("date")["fwd_ret"].rank(pct=True) - 0.5
    X = df[["a", "noise", "mkt"]].set_axis(pd.DatetimeIndex(df["date"]), axis=0)
    return X, df["target"]


def split(X, y, frac=0.7):
    cut = X.index.unique()[int(len(X.index.unique()) * frac)]
    tr = np.asarray(X.index < cut)
    return X[tr], y[tr], X[~tr], y[~tr]


FAST_RF = {"n_estimators": 50, "max_depth": 4, "min_samples_leaf": 100}
FAST_LGBM = {"n_estimators": 100, "num_leaves": 7, "min_child_samples": 100}


@pytest.mark.parametrize("cls,params", [(ForestModel, FAST_RF), (LGBMModel, FAST_LGBM)])
def test_trees_find_a_regime_interaction_that_linear_models_miss(cls, params):
    X, y = regime_panel()
    Xtr, ytr, Xva, yva = split(X, y)
    tree_ic = weekly_ic(Xva.index, cls(**params).fit(Xtr, ytr).predict(Xva), yva)
    lin_ic = weekly_ic(Xva.index, LinearModel("ols").fit(Xtr, ytr).predict(Xva), yva)
    assert tree_ic > 0.15
    assert abs(lin_ic) < 0.05


def test_missing_values_are_handled():
    X, y = regime_panel(n_weeks=60)
    X = X.copy()
    X.iloc[::7, 0] = np.nan
    for m in (ForestModel(**FAST_RF), LGBMModel(**FAST_LGBM)):
        pred = m.fit(X, y).predict(X)
        assert np.isfinite(pred).all()


def test_importances_rank_the_driving_features_first():
    X, y = regime_panel()
    m = LGBMModel(**FAST_LGBM).fit(X, y)
    assert set(m.importance().index[:2]) == {"a", "mkt"}
    assert m.importance().sum() == pytest.approx(1.0)
    assert m.shap(X).index[0] == "a"
    rf = ForestModel(**FAST_RF).fit(X, y)
    assert rf.importance().idxmin() == "noise"


def test_permutation_importance_shuffles_within_weeks():
    X, y = regime_panel()
    Xtr, ytr, Xva, yva = split(X, y)
    m = LGBMModel(**FAST_LGBM).fit(Xtr, ytr)
    imp = permutation_importance(m, Xva, yva)
    assert imp.index[0] == "a" and imp["a"] > 0.1
    assert abs(imp["noise"]) < 0.02
    assert imp["mkt"] == pytest.approx(0.0, abs=1e-12)  # constant within a week: unchanged


def test_tree_specs():
    assert repr(make_model("lgbm")()).startswith("lgbm")
    assert make_model("rf")().label == "rf"
    with pytest.raises(ValueError):
        tuned_tree("xgb")
    with pytest.raises(ValueError):
        make_model("rf:deep")


def test_lgbm_splits_sector_as_a_category():
    """Sector 2 does well, 1 and 3 badly: a category, not an ordered number."""
    rng = np.random.default_rng(1)
    weeks = pd.date_range("2016-01-08", periods=120, freq="W-FRI")
    rows = []
    for w in weeks:
        sec = rng.integers(1, 4, size=60)
        ret = np.where(sec == 2, 0.03, -0.015) + rng.normal(scale=0.02, size=60)
        rows += [(w, float(s), r) for s, r in zip(sec, ret, strict=True)]
    df = pd.DataFrame(rows, columns=["date", "sector", "fwd_ret"])
    y = df.groupby("date")["fwd_ret"].rank(pct=True) - 0.5
    X = df[["sector"]].set_axis(pd.DatetimeIndex(df["date"]), axis=0)
    m = LGBMModel(n_estimators=30, num_leaves=3, min_child_samples=50).fit(X, y)
    pred = pd.Series(m.predict(X)).groupby(df["sector"].to_numpy()).mean()
    assert pred[2.0] > pred[1.0] and pred[2.0] > pred[3.0]
    assert m.est.booster_.dump_model()["feature_infos"]["Column_0"]["values"]  # categorical
