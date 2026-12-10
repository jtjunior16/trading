"""Transforms for wide feature tables (dates x symbols).

Two kinds:
- Time-series transforms work down each column (one symbol through time) and
  only look backwards: log, log1p, sqrt, diff_k, lag_k, mean_k, pct_k.
  Named in config as strings, e.g. ["log", "mean_4"], applied in order.
- Cross-sectional transforms work across each row (all stocks on one date):
  winsorize, zscore, rank. They use only that date's values, so they can't leak
  the future, but they should see only the stocks tradable that date.

log and sqrt need positive / non-negative input; other values become NaN rather
than raising, so one bad value doesn't stop a build.
"""

import re
from collections.abc import Callable

import numpy as np
import pandas as pd

Frame = pd.DataFrame | pd.Series


def log(x: Frame) -> Frame:
    return np.log(x.where(x > 0))


def log1p(x: Frame) -> Frame:
    """log(1 + x): for returns and other values above -1."""
    return np.log1p(x.where(x > -1))


def sqrt(x: Frame) -> Frame:
    return np.sqrt(x.where(x >= 0))


def diff(x: Frame, k: int = 1) -> Frame:
    """Change over k periods."""
    return x - x.shift(k)


def lag(x: Frame, k: int = 1) -> Frame:
    """Value k periods ago."""
    return x.shift(k)


def rolling_mean(x: Frame, k: int = 4) -> Frame:
    """Average of the last k periods (this one included); needs all k."""
    return x.rolling(k, min_periods=k).mean()


def pct_change(x: Frame, k: int = 1) -> Frame:
    return x / x.shift(k) - 1


SIMPLE: dict[str, Callable[[Frame], Frame]] = {"log": log, "log1p": log1p, "sqrt": sqrt}
WINDOWED: dict[str, Callable[[Frame, int], Frame]] = {
    "diff": diff,
    "lag": lag,
    "mean": rolling_mean,
    "pct": pct_change,
}
_WINDOWED_RE = re.compile(r"^(diff|lag|mean|pct)_(\d+)$")


def parse_transform(name: str) -> Callable[[Frame], Frame]:
    """'log' -> log; 'mean_4' -> 4-period rolling mean. Raises on an unknown name."""
    if name in SIMPLE:
        return SIMPLE[name]
    m = _WINDOWED_RE.match(name)
    if m and int(m.group(2)) > 0:
        fn, k = WINDOWED[m.group(1)], int(m.group(2))
        return lambda x: fn(x, k)
    raise ValueError(
        f"unknown transform {name!r}; use one of {sorted(SIMPLE)} or "
        f"{{{','.join(WINDOWED)}}}_<k>, e.g. mean_4"
    )


def apply_transforms(x: Frame, names: list[str] | None) -> Frame:
    for name in names or []:
        x = parse_transform(name)(x)
    return x


# ------------------------------------------------------------ cross-sectional


def winsorize(x: pd.DataFrame, lower: float = 0.01, upper: float = 0.99) -> pd.DataFrame:
    """Clip each row to its own [lower, upper] quantiles."""
    lo = x.quantile(lower, axis=1)
    hi = x.quantile(upper, axis=1)
    return x.clip(lo, hi, axis=0)


def zscore(x: pd.DataFrame) -> pd.DataFrame:
    """(value - row mean) / row std. A row with no spread becomes NaN."""
    std = x.std(axis=1)
    return x.sub(x.mean(axis=1), axis=0).div(std.where(std > 0), axis=0)


def rank(x: pd.DataFrame) -> pd.DataFrame:
    """Percentile rank within each row, centred: from about -0.5 (lowest) to 0.5 (highest)."""
    return x.rank(axis=1, pct=True) - 0.5


def normalize(
    x: pd.DataFrame,
    mask: pd.DataFrame | None = None,
    method: str = "zscore",
    clip: tuple[float, float] | None = (0.01, 0.99),
) -> pd.DataFrame:
    """Cross-sectional normalisation over the stocks in `mask` (True = include).

    Values outside the mask become NaN. method: zscore, rank or none.
    """
    if mask is not None:
        x = x.where(mask.reindex(index=x.index, columns=x.columns, fill_value=False))
    if clip is not None:
        x = winsorize(x, *clip)
    if method == "zscore":
        return zscore(x)
    if method == "rank":
        return rank(x)
    if method == "none":
        return x
    raise ValueError(f"normalize method must be zscore, rank or none, got {method!r}")


def normalize_within(
    x: pd.DataFrame,
    mask: pd.DataFrame | None,
    groups: pd.Series,
    method: str = "zscore",
    clip: tuple[float, float] | None = (0.01, 0.99),
    min_size: int = 5,
) -> pd.DataFrame:
    """`normalize` separately within each group of columns (e.g. industry).

    groups: column -> group label; columns without a label form one group of
    their own. A group-week with fewer than `min_size` values becomes NaN.
    """
    labels = groups.reindex(x.columns).fillna(-1)
    out = pd.DataFrame(np.nan, index=x.index, columns=x.columns)
    m = (
        mask.reindex(index=x.index, columns=x.columns, fill_value=False)
        if mask is not None
        else pd.DataFrame(True, index=x.index, columns=x.columns)
    )
    for _, cols in labels.groupby(labels).groups.items():
        cols = list(cols)
        sub = x[cols].where(m[cols])
        enough = sub.notna().sum(axis=1) >= min_size
        z = normalize(sub, None, method, clip)
        out[cols] = z.where(enough, axis=0)
    return out
