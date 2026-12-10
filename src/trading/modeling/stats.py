"""Is a Sharpe ratio real? Bootstrap intervals and the deflated Sharpe ratio.

- `bootstrap_sharpe`: resample daily returns in blocks (circular block
  bootstrap), so the volatility clustering and autocorrelation inside each block
  survive, and report a confidence interval for the annualised Sharpe.
- `deflated_sharpe`: the probability that the true Sharpe is above zero after
  allowing for (a) non-normal returns (skew, fat tails) and (b) the number of
  variants tried: the best of N tries has a high Sharpe by luck alone (Bailey &
  Lopez de Prado, 2014).

Standard library and numpy only.
"""

import math
from statistics import NormalDist

import numpy as np
import pandas as pd

EULER_GAMMA = 0.5772156649015329
TRADING_DAYS = 252
_N = NormalDist()


def _sharpe(r: np.ndarray, periods: int) -> np.ndarray:
    """Annualised Sharpe of each row of r (0% risk-free)."""
    sd = r.std(axis=-1, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(sd > 0, r.mean(axis=-1) / sd * math.sqrt(periods), np.nan)


def bootstrap_sharpe(
    returns: pd.Series,
    samples: int = 2000,
    block: int = 21,
    alpha: float = 0.05,
    seed: int = 0,
    periods: int = TRADING_DAYS,
) -> dict:
    """Sharpe with a (1 - alpha) circular-block-bootstrap interval and P(Sharpe <= 0)."""
    r = returns.dropna().to_numpy(dtype=float)
    n = len(r)
    if n < 2 * block:
        raise ValueError(f"need at least {2 * block} returns, got {n}")
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(n / block)
    starts = rng.integers(0, n, size=(samples, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(samples, -1)[:, :n] % n
    boot = _sharpe(r[idx], periods)
    return {
        "sharpe": float(_sharpe(r, periods)),
        "low": float(np.nanquantile(boot, alpha / 2)),
        "high": float(np.nanquantile(boot, 1 - alpha / 2)),
        "p_le_zero": float(np.nanmean(boot <= 0)),
    }


def probabilistic_sharpe(
    sr: float, benchmark: float, n: int, skew: float = 0.0, kurtosis: float = 3.0
) -> float:
    """P(true Sharpe > benchmark), per-period Sharpes, kurtosis not excess (normal = 3)."""
    denom = 1 - skew * sr + (kurtosis - 1) / 4 * sr**2
    if n < 2 or denom <= 0:
        return float("nan")
    return _N.cdf((sr - benchmark) * math.sqrt(n - 1) / math.sqrt(denom))


def expected_max_sharpe(n_trials: int, sr_variance: float) -> float:
    """Expected best per-period Sharpe among `n_trials` tries with true Sharpe 0."""
    if n_trials <= 1:
        return 0.0
    a = _N.inv_cdf(1 - 1 / n_trials)
    b = _N.inv_cdf(1 - 1 / (n_trials * math.e))
    return math.sqrt(sr_variance) * ((1 - EULER_GAMMA) * a + EULER_GAMMA * b)


def deflated_sharpe(
    returns: pd.Series, n_trials: int = 1, trial_sharpes: list[float] | None = None
) -> dict:
    """Deflated Sharpe ratio of `returns` after `n_trials` variants.

    trial_sharpes: per-period Sharpes of all variants tried, for their spread.
    Without them the spread is the Sharpe estimate's own variance under a true
    Sharpe of 0, 1 / (n - 1), which is a common default.
    """
    r = returns.dropna().to_numpy(dtype=float)
    n = len(r)
    sd = r.std(ddof=1)
    sr = float(r.mean() / sd) if sd > 0 else float("nan")
    z = (r - r.mean()) / r.std(ddof=0)
    skew, kurt = float((z**3).mean()), float((z**4).mean())
    if trial_sharpes is not None and len(trial_sharpes) > 1:
        var = float(np.var(trial_sharpes, ddof=1))
    else:
        var = 1 / (n - 1)
    hurdle = expected_max_sharpe(n_trials, var)
    return {
        "n_trials": n_trials,
        "sharpe_annual": sr * math.sqrt(TRADING_DAYS),
        "hurdle_annual": hurdle * math.sqrt(TRADING_DAYS),
        "dsr": probabilistic_sharpe(sr, hurdle, n, skew, kurt),
        "skew": skew,
        "kurtosis": kurt,
    }
