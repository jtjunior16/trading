"""A small neural network: scikit-learn's MLPRegressor, averaged over seeds.

Inputs are every feature (market-wide ones included, so the network can learn
regime interactions), standardised by the training rows' mean and standard
deviation, with missing values as 0 (the training mean).

One fixed, regularised setting rather than inner tuning: tuning proved noisy
for the linear and tree models, and each fit takes ~20 s. Two hidden layers
(32, 16), L2 penalty `alpha`, Adam with early stopping. Early stopping holds
out a random 10% of the training rows; those rows overlap their neighbours'
4-week targets, so it may stop a little late, but it never sees the
validation fold. Predictions average `seeds` networks, which removes much of
the run-to-run noise of a single network.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor

DEFAULTS = {
    "hidden_layer_sizes": (32, 16),
    "alpha": 1e-2,
    "batch_size": 1024,
    "learning_rate_init": 1e-3,
    "max_iter": 50,
    "early_stopping": True,
    "validation_fraction": 0.1,
    "n_iter_no_change": 5,
}


class MLPModel:
    def __init__(self, seeds: tuple[int, ...] = (0, 1, 2), **params):
        if not seeds:
            raise ValueError("seeds must not be empty")
        self.seeds = tuple(seeds)
        self.params = {**DEFAULTS, **params}
        self.columns: list[str] = []
        self.mean: pd.Series | None = None
        self.std: pd.Series | None = None
        self.nets: list[MLPRegressor] = []

    def _prep(self, X: pd.DataFrame) -> np.ndarray:
        Z = (X[self.columns].astype(float) - self.mean) / self.std
        return Z.fillna(0.0).to_numpy()

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "MLPModel":
        self.columns = list(X.columns)
        self.mean = X.mean()
        self.std = X.std().replace(0, 1.0).fillna(1.0)
        Z, target = self._prep(X), np.asarray(y, dtype=float)
        self.nets = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for seed in self.seeds:
                self.nets.append(MLPRegressor(random_state=seed, **self.params).fit(Z, target))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        Z = self._prep(X)
        return np.mean([net.predict(Z) for net in self.nets], axis=0)

    def __repr__(self) -> str:
        epochs = [net.n_iter_ for net in self.nets]
        return (
            f"mlp({self.params['hidden_layer_sizes']}, alpha={self.params['alpha']}, "
            f"{len(self.seeds)} seeds, epochs {epochs})"
        )
