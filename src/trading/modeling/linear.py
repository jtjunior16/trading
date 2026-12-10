"""Linear models: OLS, Ridge, Lasso and Elastic Net on the stock features.

Inputs: every stock feature (z-scored within the week), missing values as 0.
Market-wide features are the same for every stock in a week, so on their own
they shift all predictions equally and can't change the ranking. With
`interactions=True` the model also gets each stock feature times each market
feature (e.g. reversal x SPY volatility), which lets a signal's strength
depend on the market regime.

Regularisation strength (and Elastic Net's L1 share) are tuned per fold by
`TunedModel`. The target is the weekly rank, so coefficients are in rank units
per standard deviation of the feature.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge

from trading.modeling.screen import stock_features
from trading.modeling.tuning import TunedModel

ESTIMATORS = {
    "ols": LinearRegression,
    "ridge": Ridge,
    "lasso": Lasso,
    "enet": ElasticNet,
}
GRIDS: dict[str, list[dict]] = {
    "ols": [{}],
    "ridge": [{"alpha": a} for a in (1.0, 10.0, 100.0, 1_000.0, 10_000.0, 100_000.0)],
    "lasso": [{"alpha": a} for a in (1e-5, 3e-5, 1e-4, 3e-4, 1e-3)],
    "enet": [
        {"alpha": a, "l1_ratio": r} for a in (3e-5, 1e-4, 3e-4, 1e-3) for r in (0.2, 0.5, 0.8)
    ],
}


def design(
    X: pd.DataFrame, stock: list[str], market: list[str], interactions: bool
) -> pd.DataFrame:
    """Stock features (NaN -> 0), plus stock x market products when asked."""
    base = X[stock].fillna(0.0)
    if not interactions or not market:
        return base
    mkt = X[market].astype(float)
    # Market features aren't z-scored by the dataset: standardise them over the rows given.
    # Fit-time means/stds are stored by LinearModel so predict uses the same scaling.
    parts = {
        f"{s}*{m}": base[s].to_numpy() * mkt[m].fillna(0.0).to_numpy()
        for s in stock
        for m in market
    }
    return pd.concat([base, pd.DataFrame(parts, index=X.index)], axis=1)


class LinearModel:
    """One scikit-learn linear estimator on the design matrix above."""

    def __init__(self, kind: str = "ridge", interactions: bool = False, **params):
        if kind not in ESTIMATORS:
            raise ValueError(f"kind must be one of {sorted(ESTIMATORS)}, got {kind!r}")
        self.kind, self.interactions, self.params = kind, interactions, params
        self.stock: list[str] = []
        self.market: list[str] = []
        self.mkt_mean: pd.Series | None = None
        self.mkt_std: pd.Series | None = None
        self.est = None

    def _scaled(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.market:
            return X
        X = X.copy()
        X[self.market] = (X[self.market] - self.mkt_mean) / self.mkt_std
        return X

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LinearModel":
        frame = X.reset_index(names="date")
        cols = list(X.columns)
        self.stock = stock_features(frame, cols)
        self.market = [c for c in cols if c not in self.stock] if self.interactions else []
        if self.market:
            self.mkt_mean = X[self.market].mean()
            self.mkt_std = X[self.market].std().replace(0, 1.0)
        D = design(self._scaled(X), self.stock, self.market, self.interactions)
        kw = dict(self.params)
        if self.kind in ("lasso", "enet"):
            kw.setdefault("max_iter", 5_000)
        self.est = ESTIMATORS[self.kind](**kw).fit(D.to_numpy(), np.asarray(y, dtype=float))
        self.columns = list(D.columns)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        D = design(self._scaled(X), self.stock, self.market, self.interactions)
        return self.est.predict(D[self.columns].to_numpy())

    def coefficients(self) -> pd.Series:
        return pd.Series(self.est.coef_, index=self.columns)

    def __repr__(self) -> str:
        coef = self.coefficients()
        nonzero = int((coef.abs() > 1e-12).sum())
        top = coef.reindex(coef.abs().sort_values(ascending=False).index[:4])
        shown = ", ".join(f"{k} {v:+.4f}" for k, v in top.items())
        return f"{self.kind}({nonzero}/{len(coef)} nonzero; top: {shown})"


def tuned_linear(kind: str, interactions: bool = False, horizon: int = 4) -> TunedModel:
    grid = GRIDS[kind]
    return TunedModel(
        lambda **p: LinearModel(kind, interactions, **p),
        grid,
        horizon=horizon,
        label=kind + ("+interactions" if interactions else ""),
    )
