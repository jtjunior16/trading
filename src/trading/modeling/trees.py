"""Tree models: random forest and LightGBM on every feature, market-wide ones included.

Trees can split on a market feature and then on a stock feature, so a signal
can switch on or off by regime (e.g. reversal only when SPY volatility is
high), which the linear models could only approximate with products.

Settings are conservative because the target is mostly noise: shallow trees,
large leaves (hundreds of stock-weeks), row and column subsampling, and few
candidates for `TunedModel` (inner tuning proved noisy for the linear models).

Importances: the forest's impurity decrease; LightGBM's gain and mean |SHAP|
(exact tree SHAP from LightGBM itself, `pred_contrib=True`).
"""

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from trading.modeling.tuning import TunedModel

SEED = 0

RF_BASE = {
    "n_estimators": 300,
    "max_features": 0.33,
    "max_samples": 0.2,  # each tree sees 20% of the rows: faster and less correlated
    "n_jobs": -1,
    "random_state": SEED,
}
RF_GRID = [
    {"max_depth": 4, "min_samples_leaf": 2000},
    {"max_depth": 8, "min_samples_leaf": 500},
]
LGBM_BASE = {
    "n_estimators": 300,
    "learning_rate": 0.03,
    "min_child_samples": 1000,
    "subsample": 0.5,
    "subsample_freq": 1,
    "colsample_bytree": 0.5,
    "reg_lambda": 10.0,
    "random_state": SEED,
    "n_jobs": -1,
    "verbose": -1,
}
LGBM_GRID = [{"num_leaves": 7}, {"num_leaves": 31}]


class ForestModel:
    """Random forest on all features; missing values as 0."""

    def __init__(self, **params):
        self.params = {**RF_BASE, **params}
        self.columns: list[str] = []
        self.est: RandomForestRegressor | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ForestModel":
        self.columns = list(X.columns)
        self.est = RandomForestRegressor(**self.params)
        self.est.fit(X.fillna(0.0).to_numpy(), np.asarray(y, dtype=float))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.est.predict(X[self.columns].fillna(0.0).to_numpy())

    def importance(self) -> pd.Series:
        return pd.Series(self.est.feature_importances_, index=self.columns).sort_values(
            ascending=False
        )

    def __repr__(self) -> str:
        top = ", ".join(self.importance().index[:4])
        p = {k: self.params[k] for k in ("max_depth", "min_samples_leaf") if k in self.params}
        return f"rf({p}; top: {top})"


class LGBMModel:
    """LightGBM regressor on all features; it handles missing values itself."""

    def __init__(self, **params):
        self.params = {**LGBM_BASE, **params}
        self.columns: list[str] = []
        self.est: lgb.LGBMRegressor | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LGBMModel":
        self.columns = list(X.columns)
        self.est = lgb.LGBMRegressor(**self.params)
        # A "sector" column (integer industry label) is split on as a category, not a number.
        cats = [i for i, c in enumerate(self.columns) if c == "sector"]
        self.est.fit(
            X.to_numpy(dtype=float),
            np.asarray(y, dtype=float),
            categorical_feature=cats or "auto",
        )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.est.predict(X[self.columns].to_numpy(dtype=float))

    def importance(self) -> pd.Series:
        gain = self.est.booster_.feature_importance(importance_type="gain")
        s = pd.Series(gain, index=self.columns)
        return (s / s.sum()).sort_values(ascending=False)

    def shap(self, X: pd.DataFrame) -> pd.Series:
        """Mean |SHAP value| per feature on X (the last column LightGBM returns is the bias)."""
        contrib = self.est.predict(X[self.columns].to_numpy(dtype=float), pred_contrib=True)
        return pd.Series(np.abs(contrib[:, :-1]).mean(axis=0), index=self.columns).sort_values(
            ascending=False
        )

    def __repr__(self) -> str:
        top = ", ".join(self.importance().index[:4])
        return f"lgbm(num_leaves={self.params.get('num_leaves')}; top gain: {top})"


def tuned_tree(kind: str, horizon: int = 4) -> TunedModel:
    if kind == "rf":
        return TunedModel(lambda **p: ForestModel(**p), RF_GRID, horizon=horizon, label="rf")
    if kind == "lgbm":
        return TunedModel(lambda **p: LGBMModel(**p), LGBM_GRID, horizon=horizon, label="lgbm")
    raise ValueError(f"kind must be rf or lgbm, got {kind!r}")
