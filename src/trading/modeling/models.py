"""Models share one interface, and `cross_validate` scores any of them the same way.

A model has `fit(X, y)` (returns itself) and `predict(X)` (one score per row;
higher = expected to do better). X holds the feature columns and is indexed by
each row's date (so a model can work week by week); y is the target.

X keeps missing values; each model decides how to handle them. Filling with 0
is the usual choice: stock features are z-scored across each week, so 0 means
"average that week".
"""

from collections.abc import Callable
from typing import Protocol

import numpy as np
import pandas as pd

from trading.modeling.cv import Fold
from trading.modeling.screen import (
    THRESHOLD,
    greedy_clusters,
    ic_table,
    rank_correlation,
    stock_features,
    summarize_ics,
)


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
        return self.sign * np.nan_to_num(X[self.feature].to_numpy(dtype=float))

    def __repr__(self) -> str:
        return f"FeatureModel({self.feature!r}, sign={self.sign:+g})"


class CompositeModel:
    """Equal-weighted average of signed features, chosen from the training rows only.

    fit: weekly IC of every stock feature on the training rows; keep those with
    |Newey-West t| >= `min_t`; cluster them (|rho| >= `threshold`) and keep each
    cluster's strongest; sign each by its training IC. If none pass, keep the
    single strongest. predict: the mean of the signed (z-scored) features, a
    missing value counting as 0.
    """

    def __init__(self, min_t: float = 2.0, threshold: float = THRESHOLD, horizon: int = 4):
        self.min_t = min_t
        self.threshold = threshold
        self.horizon = horizon
        self.weights: dict[str, float] = {}

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "CompositeModel":
        df = X.reset_index(names="date").assign(_y=np.asarray(y, dtype=float))
        feats = stock_features(df, list(X.columns))
        table = summarize_ics(ic_table(df, feats, "_y"), self.horizon)
        t = table["ic_t"].astype(float)
        strong = t[t.abs() >= self.min_t]
        if strong.empty:
            strong = t.loc[[t.abs().idxmax()]]
        corr = rank_correlation(df, list(strong.index))
        leaders = [ld for ld, _ in greedy_clusters(strong.abs(), corr, self.threshold)]
        self.weights = {f: float(np.sign(strong[f])) for f in leaders}
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        cols = list(self.weights)
        signed = X[cols].fillna(0.0).to_numpy(dtype=float) * np.array(
            [self.weights[c] for c in cols]
        )
        return signed.mean(axis=1)

    def __repr__(self) -> str:
        return f"CompositeModel({self.weights})"


def _options(text: str) -> dict[str, float]:
    """'t=2,rho=0.6' -> {'t': 2.0, 'rho': 0.6}."""
    out = {}
    for part in filter(None, text.split(",")):
        k, _, v = part.partition("=")
        out[k.strip()] = float(v)
    return out


def make_model(spec: str) -> Callable[[], Model]:
    """A factory for fresh models from a spec string.

    feature:<name>[:-1]       one feature (optionally sign-flipped)
    composite[:t=2,rho=0.7]   CompositeModel(min_t, threshold)
    ols | ridge | lasso | enet[:interactions]   tuned linear model (trading.modeling.linear)
    rf | lgbm                 tuned tree model (trading.modeling.trees)
    mlp                       small neural network, 3 seeds (trading.modeling.mlp)
    """
    kind, _, rest = spec.partition(":")
    if kind == "feature" and rest:
        name, _, sign = rest.partition(":")
        s = float(sign) if sign else 1.0
        return lambda: FeatureModel(name, s)
    if kind == "composite":
        o = _options(rest)
        return lambda: CompositeModel(min_t=o.get("t", 2.0), threshold=o.get("rho", THRESHOLD))
    if kind in ("ols", "ridge", "lasso", "enet"):
        from trading.modeling.linear import tuned_linear

        if rest not in ("", "interactions"):
            raise ValueError(f"{kind} takes no options or ':interactions', got {rest!r}")
        return lambda: tuned_linear(kind, interactions=rest == "interactions")
    if kind in ("rf", "lgbm") and not rest:
        from trading.modeling.trees import tuned_tree

        return lambda: tuned_tree(kind)
    if kind == "mlp" and not rest:
        from trading.modeling.mlp import MLPModel

        return MLPModel
    raise ValueError(
        f"unknown model spec {spec!r}; e.g. feature:mom_12_1, composite, ridge, lasso:interactions"
    )


def _X(rows: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    return rows[features].set_axis(pd.DatetimeIndex(rows["date"], name="date"), axis=0)


def cross_validate(
    factory: Callable[[], Model],
    df: pd.DataFrame,
    features: list[str],
    folds: list[Fold],
    target: str = "target",
) -> pd.DataFrame:
    """Out-of-sample predictions: a fresh model per fold, fit on its train rows only.

    Returns one row per validation row: date, symbol, fold, pred, target, fwd_ret.
    `result.attrs["models"]` maps each fold to its fitted model, for inspection.
    """
    out, fitted = [], {}
    for fold in folds:
        tr, va = df.iloc[fold.train], df.iloc[fold.valid]
        model = factory().fit(_X(tr, features), tr[target])
        pred = model.predict(_X(va, features))
        fitted[fold.name] = model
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
    result = pd.concat(out, ignore_index=True)
    result.attrs["models"] = fitted
    return result
