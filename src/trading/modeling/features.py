"""Feature registry: named functions from a `Panel` to a weekly feature table.

Two kinds of feature:
- stock: returns a table (weeks x stocks). After its transforms it is
  normalised across the stocks tradable each week (z-score by default), so a
  value means "high or low compared with the other members that week".
- market: returns one Series (weeks), the same for every stock (e.g. SPY's
  trend). It is not normalised across stocks, since it has no spread there.

Every function looks only at data up to and including each week's last trading
day. Windows are in weeks; features built from daily data use 5 trading days
per week and sample the result on each week's last trading day. Rolling
statistics need 80% of the window present.

Config (config.yaml `modeling.features`) maps a name to a spec:
    mom: {fn: momentum, params: {lookback: [4, 12, 26, 52]}}
    vol: {fn: realized_vol, params: {weeks: 12}, transforms: [log]}
A parameter given as a list expands into one feature per value (mom_4, mom_12,
...); several lists expand to every combination. `neutral: sector` normalises a
stock feature within each Fama-French industry instead of across all stocks,
so "cheap" means cheap against its peers.

Fundamental features read the panel's point-in-time tables
(trading.fundamentals): a value is used only once it was filed, at least a day
before the signal date. Ratios need a positive denominator (book equity,
assets, revenue, market cap), otherwise they are missing.
"""

import inspect
import itertools
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from trading.modeling.panel import Panel
from trading.modeling.transforms import apply_transforms, normalize, normalize_within

DAYS_PER_WEEK = 5
TRADING_DAYS = 252
WEEKS_PER_YEAR = 52
MIN_FRACTION = 0.8
MARKET_PARAMS = ("symbol", "benchmark", "long", "short")
NEUTRAL = (None, "sector")


@dataclass(frozen=True)
class Registered:
    fn: Callable
    kind: str  # "stock" or "market"
    group: str = "price"  # "price", "fundamental" or "market": for choosing feature sets


FEATURES: dict[str, Registered] = {}


GROUPS = ("price", "fundamental", "market")


def feature(kind: str = "stock", group: str | None = None):
    """Register a feature function under its own name.

    group defaults to "market" for market features and "price" otherwise.
    """
    if kind not in ("stock", "market"):
        raise ValueError(f"kind must be stock or market, got {kind!r}")
    group = group or ("market" if kind == "market" else "price")
    if group not in GROUPS:
        raise ValueError(f"group must be one of {GROUPS}, got {group!r}")

    def deco(fn):
        FEATURES[fn.__name__] = Registered(fn, kind, group)
        return fn

    return deco


def _minp(window: int) -> int:
    return max(1, int(np.ceil(window * MIN_FRACTION)))


def _at_weeks(daily: pd.DataFrame | pd.Series, panel: Panel):
    return daily.reindex(panel.weeks)


# ------------------------------------------------------------- stock features


@feature()
def momentum(panel: Panel, lookback: int = 52, skip: int = 0) -> pd.DataFrame:
    """Return from `lookback` weeks ago to `skip` weeks ago (52 and 4 = 12-1 month momentum)."""
    if skip >= lookback:
        raise ValueError(f"skip ({skip}) must be less than lookback ({lookback})")
    c = panel.close
    return c.shift(skip) / c.shift(lookback) - 1


@feature()
def realized_vol(panel: Panel, weeks: int = 12) -> pd.DataFrame:
    """Annualised standard deviation of daily returns over the last `weeks`."""
    w = weeks * DAYS_PER_WEEK
    vol = panel.daily_returns.rolling(w, min_periods=_minp(w)).std() * np.sqrt(TRADING_DAYS)
    return _at_weeks(vol, panel)


@feature()
def downside_vol(panel: Panel, weeks: int = 12) -> pd.DataFrame:
    """Annualised root mean square of negative daily returns (positive days count as 0)."""
    w = weeks * DAYS_PER_WEEK
    r = panel.daily_returns
    down = r.clip(upper=0) ** 2
    dv = np.sqrt(down.rolling(w, min_periods=_minp(w)).mean() * TRADING_DAYS)
    return _at_weeks(dv, panel)


@feature()
def dist_from_high(panel: Panel, weeks: int = 52) -> pd.DataFrame:
    """Week's close / highest daily close over the last `weeks` - 1 (0 = at the high)."""
    w = weeks * DAYS_PER_WEEK
    high = panel.daily_close.rolling(w, min_periods=_minp(w)).max()
    return panel.close / _at_weeks(high, panel) - 1


@feature()
def dist_from_low(panel: Panel, weeks: int = 52) -> pd.DataFrame:
    """Week's close / lowest daily close over the last `weeks` - 1 (0 = at the low)."""
    w = weeks * DAYS_PER_WEEK
    low = panel.daily_close.rolling(w, min_periods=_minp(w)).min()
    return panel.close / _at_weeks(low, panel) - 1


@feature()
def max_drawdown(panel: Panel, weeks: int = 52, chunk: int = 200) -> pd.DataFrame:
    """Largest peak-to-trough fall in weekly closes within the last `weeks` (<= 0)."""
    c = panel.close.to_numpy(dtype=float)
    t, n = c.shape
    out = np.full((t, n), np.nan)
    if t >= weeks:
        for j in range(0, n, chunk):
            win = sliding_window_view(c[:, j : j + chunk], weeks, axis=0)  # (t-w+1, cols, w)
            peak = np.fmax.accumulate(win, axis=2)
            with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN windows -> NaN
                dd = np.nanmin(win / peak - 1, axis=2)
            enough = (~np.isnan(win)).sum(axis=2) >= _minp(weeks)
            out[weeks - 1 :, j : j + chunk] = np.where(enough, dd, np.nan)
    return pd.DataFrame(out, index=panel.close.index, columns=panel.close.columns)


@feature()
def price_to_ma(panel: Panel, weeks: int = 40) -> pd.DataFrame:
    """Close / its `weeks`-week moving average - 1."""
    c = panel.close
    return c / c.rolling(weeks, min_periods=_minp(weeks)).mean() - 1


@feature()
def ma_crossover(panel: Panel, fast: int = 10, slow: int = 40) -> pd.DataFrame:
    """Moving average over the last `fast` / moving average over the last `slow` - 1."""
    if fast >= slow:
        raise ValueError(f"fast ({fast}) must be less than slow ({slow})")
    c = panel.close
    return (
        c.rolling(fast, min_periods=_minp(fast)).mean()
        / c.rolling(slow, min_periods=_minp(slow)).mean()
        - 1
    )


@feature()
def dollar_volume(panel: Panel, weeks: int = 4) -> pd.DataFrame:
    """Average weekly dollar volume over the last `weeks` (a size and liquidity proxy)."""
    return panel.dollar_volume.rolling(weeks, min_periods=_minp(weeks)).mean()


@feature()
def volume_ratio(panel: Panel, short: int = 4, long: int = 52) -> pd.DataFrame:
    """Average weekly dollar volume over `short` weeks / over `long` weeks."""
    if short >= long:
        raise ValueError(f"short ({short}) must be less than long ({long})")
    dv = panel.dollar_volume
    return (
        dv.rolling(short, min_periods=_minp(short)).mean()
        / dv.rolling(long, min_periods=_minp(long)).mean()
    )


@feature()
def amihud(panel: Panel, weeks: int = 12) -> pd.DataFrame:
    """Amihud illiquidity: mean of |daily return| per $1M traded, over the last `weeks`."""
    w = weeks * DAYS_PER_WEEK
    dv = panel.daily_dollar_volume
    ratio = panel.daily_returns.abs() / dv.where(dv > 0) * 1e6
    return _at_weeks(ratio.rolling(w, min_periods=_minp(w)).mean(), panel)


def _market_moments(panel: Panel, weeks: int, benchmark: str):
    """Rolling weekly moments of each stock against `benchmark`, on overlapping weeks only."""
    r = panel.returns
    m = panel.market_close[benchmark].pct_change(fill_method=None)
    # The benchmark's return, kept only in weeks where the stock also has one.
    mb = pd.DataFrame(1.0, index=r.index, columns=r.columns).mul(m, axis=0).where(r.notna())
    r = r.where(mb.notna())
    roll = {"window": weeks, "min_periods": _minp(weeks)}
    mean_r, mean_m = r.rolling(**roll).mean(), mb.rolling(**roll).mean()
    var_r = (r**2).rolling(**roll).mean() - mean_r**2
    var_m = (mb**2).rolling(**roll).mean() - mean_m**2
    cov = (r * mb).rolling(**roll).mean() - mean_r * mean_m
    return var_r.clip(lower=0), var_m.where(var_m > 0), cov


@feature()
def beta(panel: Panel, weeks: int = 52, benchmark: str = "SPY") -> pd.DataFrame:
    """Beta of weekly returns to `benchmark` over the last `weeks`."""
    _, var_m, cov = _market_moments(panel, weeks, benchmark)
    return cov / var_m


@feature()
def market_correlation(panel: Panel, weeks: int = 52, benchmark: str = "SPY") -> pd.DataFrame:
    """Correlation of weekly returns with `benchmark` over the last `weeks`."""
    var_r, var_m, cov = _market_moments(panel, weeks, benchmark)
    return cov / np.sqrt(var_r.where(var_r > 0) * var_m)


@feature()
def idio_vol(panel: Panel, weeks: int = 52, benchmark: str = "SPY") -> pd.DataFrame:
    """Annualised volatility of weekly returns left after removing beta x `benchmark`."""
    var_r, var_m, cov = _market_moments(panel, weeks, benchmark)
    resid = (var_r - cov**2 / var_m).clip(lower=0)
    return np.sqrt(resid * WEEKS_PER_YEAR)


# ------------------------------------------------------- fundamental features


def _fund(panel: Panel, name: str) -> pd.DataFrame:
    t = panel.fund.get(name)
    if t is None:
        return pd.DataFrame(np.nan, index=panel.weeks, columns=panel.close.columns)
    return t.reindex(index=panel.weeks, columns=panel.close.columns)


def _pos(x: pd.DataFrame) -> pd.DataFrame:
    return x.where(x > 0)


@feature(group="fundamental")
def market_cap(panel: Panel) -> pd.DataFrame:
    """Shares outstanding x raw close (split-adjusted share count)."""
    return _pos(_fund(panel, "market_cap"))


@feature(group="fundamental")
def book_to_market(panel: Panel) -> pd.DataFrame:
    """Book equity / market cap; missing when equity isn't positive."""
    return _pos(_fund(panel, "equity")) / market_cap(panel)


@feature(group="fundamental")
def earnings_yield(panel: Panel) -> pd.DataFrame:
    """Trailing-12-month net income / market cap (negative when losing money)."""
    return _fund(panel, "net_income") / market_cap(panel)


@feature(group="fundamental")
def sales_to_price(panel: Panel) -> pd.DataFrame:
    """Trailing-12-month revenue / market cap."""
    return _fund(panel, "revenue") / market_cap(panel)


@feature(group="fundamental")
def cash_flow_yield(panel: Panel) -> pd.DataFrame:
    """Trailing-12-month operating cash flow / market cap."""
    return _fund(panel, "op_cash_flow") / market_cap(panel)


@feature(group="fundamental")
def roe(panel: Panel) -> pd.DataFrame:
    """Trailing-12-month net income / book equity (positive equity only)."""
    return _fund(panel, "net_income") / _pos(_fund(panel, "equity"))


@feature(group="fundamental")
def roa(panel: Panel) -> pd.DataFrame:
    """Trailing-12-month net income / total assets."""
    return _fund(panel, "net_income") / _pos(_fund(panel, "assets"))


@feature(group="fundamental")
def cfo_to_assets(panel: Panel) -> pd.DataFrame:
    """Trailing-12-month operating cash flow / total assets."""
    return _fund(panel, "op_cash_flow") / _pos(_fund(panel, "assets"))


@feature(group="fundamental")
def accruals(panel: Panel) -> pd.DataFrame:
    """(Net income - operating cash flow) / assets: earnings not backed by cash."""
    return (_fund(panel, "net_income") - _fund(panel, "op_cash_flow")) / _pos(
        _fund(panel, "assets")
    )


@feature(group="fundamental")
def gross_profitability(panel: Panel) -> pd.DataFrame:
    """Trailing-12-month gross profit / total assets (sparse: many industries don't report it)."""
    return _fund(panel, "gross_profit") / _pos(_fund(panel, "assets"))


@feature(group="fundamental")
def operating_margin(panel: Panel) -> pd.DataFrame:
    """Trailing-12-month operating income / revenue."""
    return _fund(panel, "operating_income") / _pos(_fund(panel, "revenue"))


@feature(group="fundamental")
def leverage(panel: Panel) -> pd.DataFrame:
    """Total liabilities / total assets."""
    return _fund(panel, "liabilities") / _pos(_fund(panel, "assets"))


@feature(group="fundamental")
def asset_growth(panel: Panel) -> pd.DataFrame:
    """Total assets / total assets about a year earlier - 1."""
    return _fund(panel, "assets") / _pos(_fund(panel, "assets_prev")) - 1


@feature(group="fundamental")
def sales_growth(panel: Panel) -> pd.DataFrame:
    """Trailing-12-month revenue / the same a year earlier - 1."""
    return _fund(panel, "revenue") / _pos(_fund(panel, "revenue_prev")) - 1


@feature(group="fundamental")
def share_issuance(panel: Panel) -> pd.DataFrame:
    """Shares outstanding / shares about a year earlier - 1 (negative = buybacks)."""
    return _fund(panel, "shares") / _pos(_fund(panel, "shares_prev")) - 1


@feature(group="fundamental")
def earnings_change_q(panel: Panel) -> pd.DataFrame:
    """(Latest quarter's net income - same quarter a year earlier) / assets."""
    return (_fund(panel, "net_income_q") - _fund(panel, "net_income_q_yago")) / _pos(
        _fund(panel, "assets")
    )


# ------------------------------------------------------------ market features


@feature("market")
def market_return(panel: Panel, symbol: str = "SPY", weeks: int = 12) -> pd.Series:
    """`symbol`'s return over the last `weeks`."""
    return panel.market_close[symbol].pct_change(weeks, fill_method=None)


@feature("market")
def market_trend(panel: Panel, symbol: str = "SPY", weeks: int = 40) -> pd.Series:
    """`symbol`'s close / its `weeks`-week moving average - 1."""
    c = panel.market_close[symbol]
    return c / c.rolling(weeks, min_periods=_minp(weeks)).mean() - 1


@feature("market")
def market_vol(panel: Panel, symbol: str = "SPY", weeks: int = 4) -> pd.Series:
    """`symbol`'s annualised daily-return volatility over the last `weeks`."""
    w = weeks * DAYS_PER_WEEK
    r = panel.market_daily[symbol].pct_change(fill_method=None)
    return (r.rolling(w, min_periods=_minp(w)).std() * np.sqrt(TRADING_DAYS)).reindex(panel.weeks)


@feature("market")
def spread_return(
    panel: Panel, long: str = "IEF", short: str = "SHY", weeks: int = 12
) -> pd.Series:
    """Return of `long` minus return of `short` over the last `weeks` (IEF - SHY: rates curve)."""
    mc = panel.market_close
    return mc[long].pct_change(weeks, fill_method=None) - mc[short].pct_change(
        weeks, fill_method=None
    )


@feature("market")
def breadth(panel: Panel, weeks: int = 40) -> pd.Series:
    """Share of tradable stocks closing above their `weeks`-week moving average."""
    gap = price_to_ma(panel, weeks).where(panel.tradable)
    return (gap > 0).astype(float).where(gap.notna()).mean(axis=1)


# ------------------------------------------------------------------ building


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    fn: str
    params: dict = field(default_factory=dict)
    transforms: tuple[str, ...] = ()
    neutral: str | None = None  # "sector": normalise within each industry

    @property
    def kind(self) -> str:
        return FEATURES[self.fn].kind


def _value_label(v) -> str:
    return str(v).replace(".", "p").replace("-", "m")


def expand_specs(config: dict) -> list[FeatureSpec]:
    """Config mapping -> one FeatureSpec per feature, list parameters expanded.

    Raises on an unknown function, unknown parameter or duplicate name.
    """
    specs: list[FeatureSpec] = []
    for key, raw in config.items():
        fn = raw.get("fn")
        if fn not in FEATURES:
            raise ValueError(f"feature {key!r}: unknown fn {fn!r}; known: {sorted(FEATURES)}")
        params = dict(raw.get("params") or {})
        transforms = tuple(raw.get("transforms") or ())
        neutral = raw.get("neutral")
        if neutral not in NEUTRAL:
            raise ValueError(f"feature {key!r}: neutral must be one of {NEUTRAL}, got {neutral!r}")
        if neutral and FEATURES[fn].kind != "stock":
            raise ValueError(f"feature {key!r}: only stock features can be sector-neutral")
        apply_transforms(pd.Series(dtype=float), list(transforms))  # validates the names
        listed = [k for k, v in params.items() if isinstance(v, list)]
        combos = itertools.product(*(params[k] for k in listed)) if listed else [()]
        sig = inspect.signature(FEATURES[fn].fn)
        for combo in combos:
            p = {**params, **dict(zip(listed, combo, strict=True))}
            try:
                sig.bind(None, **p)
            except TypeError as e:
                raise ValueError(f"feature {key!r}: bad params {p} for {fn}: {e}") from None
            name = "_".join([key, *map(_value_label, combo)])
            specs.append(FeatureSpec(name, fn, p, transforms, neutral))
    names = [s.name for s in specs]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ValueError(f"duplicate feature names: {dupes}")
    return specs


def market_symbols_needed(specs: list[FeatureSpec]) -> list[str]:
    """Market symbols the specs refer to, in first-use order."""
    syms = [s.params[k] for s in specs for k in MARKET_PARAMS if k in s.params]
    for s in specs:  # defaults the config didn't override
        for k, prm in inspect.signature(FEATURES[s.fn].fn).parameters.items():
            if k in MARKET_PARAMS and k not in s.params:
                syms.append(prm.default)
    # Only strings are symbols: volume_ratio's short/long are window lengths.
    return list(dict.fromkeys(s for s in syms if isinstance(s, str)))


def compute_feature(panel: Panel, spec: FeatureSpec):
    """One feature after its transforms, before cross-sectional normalisation."""
    raw = FEATURES[spec.fn].fn(panel, **spec.params)
    return apply_transforms(raw, list(spec.transforms))


def compute_features(
    panel: Panel,
    specs: list[FeatureSpec],
    method: str = "zscore",
    clip: tuple[float, float] | None = (0.01, 0.99),
) -> dict[str, pd.DataFrame | pd.Series]:
    """Every feature, stock features normalised across each week's tradable stocks."""
    out: dict[str, pd.DataFrame | pd.Series] = {}
    for spec in specs:
        x = compute_feature(panel, spec)
        if spec.kind == "stock" and spec.neutral == "sector":
            x = normalize_within(x, panel.tradable, panel.sector, method=method, clip=clip)
        elif spec.kind == "stock":
            x = normalize(x, mask=panel.tradable, method=method, clip=clip)
        out[spec.name] = x
    return out
