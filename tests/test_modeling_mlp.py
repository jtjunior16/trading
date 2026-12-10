"""The MLP model."""

import numpy as np
import pandas as pd
import pytest

from trading.modeling.mlp import MLPModel
from trading.modeling.models import make_model
from trading.modeling.tuning import weekly_ic


def regime_panel(n_weeks=200, n=60, seed=0):
    """Returns follow `a` when the market feature is up, `-a` when down: an interaction."""
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2016-01-08", periods=n_weeks, freq="W-FRI")
    rows = []
    for w in weeks:
        a, noise = rng.normal(size=(2, n))
        m = rng.choice([-1.0, 1.0])
        ret = 0.03 * m * a + rng.normal(scale=0.05, size=n)
        rows += [(w, a[i], noise[i], m, ret[i]) for i in range(n)]
    df = pd.DataFrame(rows, columns=["date", "a", "noise", "mkt", "fwd_ret"])
    df["target"] = df.groupby("date")["fwd_ret"].rank(pct=True) - 0.5
    return df[["a", "noise", "mkt"]].set_axis(pd.DatetimeIndex(df["date"]), axis=0), df["target"]


def split(X, y, frac=0.7):
    cut = X.index.unique()[int(len(X.index.unique()) * frac)]
    tr = np.asarray(X.index < cut)
    return X[tr], y[tr], X[~tr], y[~tr]


FAST = {"hidden_layer_sizes": (16,), "max_iter": 30, "batch_size": 256}


def test_mlp_learns_a_regime_interaction():
    X, y = regime_panel(n_weeks=200)
    Xtr, ytr, Xva, yva = split(X, y)
    m = MLPModel(seeds=(0,), **FAST).fit(Xtr, ytr)
    assert weekly_ic(Xva.index, m.predict(Xva), yva) > 0.15


def test_seed_average_and_reproducibility():
    X, y = regime_panel(n_weeks=60)
    a = MLPModel(seeds=(0, 1), **FAST).fit(X, y)
    b = MLPModel(seeds=(0, 1), **FAST).fit(X, y)
    assert np.allclose(a.predict(X), b.predict(X))
    singles = [MLPModel(seeds=(s,), **FAST).fit(X, y).predict(X) for s in (0, 1)]
    assert np.allclose(a.predict(X), np.mean(singles, axis=0))
    with pytest.raises(ValueError, match="seeds"):
        MLPModel(seeds=())


def test_missing_values_and_constant_columns():
    X, y = regime_panel(n_weeks=40)
    X = X.copy()
    X.iloc[::5, 0] = np.nan
    X["const"] = 1.0
    m = MLPModel(seeds=(0,), **FAST).fit(X, y)
    assert np.isfinite(m.predict(X)).all()
    assert "seeds" in repr(m) and repr(make_model("mlp")()).startswith("mlp")
