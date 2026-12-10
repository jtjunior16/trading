"""Models share one interface, and `cross_validate` scores any of them the same way.

A model has `fit(X, y)` (returns itself) and `predict(X)` (one score per row;
higher = expected to do better). X holds the feature columns, y the target.
Later PRs add linear, tree and MLP models with the same interface.

Missing feature values are filled with 0 before fit and predict. Stock
features are z-scored across each week, so 0 means "average that week".
"""

from collections.abc import Callable
from typing import Protocol

import numpy as np
import pandas as pd

from trading.modeling.cv import Fold


class Model(Protocol):
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "Model": ...

    def predict(self, X: pd.DataFrame) -> np.ndarray: ...


class FeatureModel:
    """Predict with one feature as it is (sign=-1 flips it, e.g. for reversal). Nothing to fit."""

    def __init__(self, feature: str, sign: float = 1.0):
        if sign not in (1, -1):
            raise ValueError(f"sign must be 1 or -1, got {sign}")
        self.feature = feature
        self.sign = float(sign)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "FeatureModel":
        if self.feature not in X.columns:
            raise KeyError(f"feature {self.feature!r} not in the dataset")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.sign * X[self.feature].to_numpy(dtype=float)

    def __repr__(self) -> str:
        return f"FeatureModel({self.feature!r}, sign={self.sign:+g})"


def make_model(spec: str) -> Callable[[], Model]:
    """'feature:mom_12_1' or 'feature:mom_4:-1' -> a factory for fresh models."""
    kind, _, rest = spec.partition(":")
    if kind == "feature" and rest:
        name, _, sign = rest.partition(":")
        s = float(sign) if sign else 1.0
        return lambda: FeatureModel(name, s)
    raise ValueError(f"unknown model spec {spec!r}; e.g. feature:mom_12_1 or feature:mom_4:-1")


def cross_validate(
    factory: Callable[[], Model],
    df: pd.DataFrame,
    features: list[str],
    folds: list[Fold],
    target: str = "target",
) -> pd.DataFrame:
    """Out-of-sample predictions: a fresh model per fold, fit on its train rows only.

    Returns one row per validation row: date, symbol, fold, pred, target, fwd_ret.
    """
    out = []
    for fold in folds:
        tr, va = df.iloc[fold.train], df.iloc[fold.valid]
        model = factory().fit(tr[features].fillna(0.0), tr[target])
        pred = model.predict(va[features].fillna(0.0))
        out.append(
            pd.DataFrame(
                {
                    "date": va["date"].to_numpy(),
                    "symbol": va["symbol"].to_numpy(),
                    "fold": fold.name,
                    "pred": np.asarray(pred, dtype=float),
                    "target": va[target].to_numpy(),
                    "fwd_ret": va["fwd_ret"].to_numpy(),
                }
            )
        )
    if not out:
        raise ValueError("no folds to cross-validate")
    return pd.concat(out, ignore_index=True)
