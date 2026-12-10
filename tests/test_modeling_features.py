"""Feature registry: values on known inputs, config expansion, and no lookahead."""

import numpy as np
import pandas as pd
import pytest

from trading.modeling.dataset import load_modeling_config
from trading.modeling.features import (
    FEATURES,
    FeatureSpec,
    beta,
    breadth,
    compute_feature,
    compute_features,
    expand_specs,
    idio_vol,
    market_correlation,
    market_symbols_needed,
    max_drawdown,
    momentum,
    realized_vol,
)
from trading.modeling.panel import build_panel


def test_momentum_with_skip(bars):
    p = bars.panel()
    m = momentum(p, lookback=12, skip=4)
    t = 20
    assert m.iloc[t, 0] == pytest.approx(p.close.iloc[t - 4, 0] / p.close.iloc[t - 12, 0] - 1)
    assert m.iloc[:12].isna().all().all()
    with pytest.raises(ValueError, match="skip"):
        momentum(p, lookback=4, skip=4)


def test_vol_is_zero_for_steady_growth(bars):
    bars.close["S02"] = 100 * 1.001 ** np.arange(len(bars.dates))
    v = realized_vol(bars.panel(), weeks=4)
    assert v["S02"].dropna().abs().max() < 1e-9
    assert v["S03"].dropna().gt(0).all()


def test_beta_correlation_and_idio_vol_of_a_levered_copy(bars):
    spy_ret = bars.close["SPY"].pct_change()
    bars.close["S02"] = 50 * (1 + 2 * spy_ret.fillna(0)).cumprod()  # 2x SPY daily
    p = bars.panel()
    # Weekly returns of a daily-levered copy are close to, not exactly, 2x.
    assert beta(p, weeks=26)["S02"].dropna().iloc[-1] == pytest.approx(2.0, abs=0.05)
    assert market_correlation(p, weeks=26)["S02"].dropna().iloc[-1] == pytest.approx(1, abs=1e-3)
    assert idio_vol(p, weeks=26)["S02"].dropna().iloc[-1] < 0.02
    assert abs(market_correlation(p, weeks=26)["S03"].dropna().iloc[-1]) < 0.6


def test_max_drawdown_on_known_path(bars):
    p = bars.panel()
    path = np.full(len(p.weeks), 100.0)
    path[10:13] = [120.0, 90.0, 110.0]  # peak 120 -> trough 90 = -25%
    close = p.close.copy()
    close["S02"] = path
    p2 = p.__class__(**{**p.__dict__, "close": close})
    dd = max_drawdown(p2, weeks=8)["S02"]
    assert dd.iloc[12] == pytest.approx(-0.25)
    assert dd.iloc[30] == pytest.approx(0.0)  # window has moved past the fall
    assert dd.iloc[:7].isna().all()


def test_breadth_counts_tradable_stocks_above_their_average(bars):
    p = bars.panel()
    b = breadth(p, weeks=10).dropna()
    assert ((b >= 0) & (b <= 1)).all()
    above = (p.close / p.close.rolling(10, min_periods=8).mean() - 1 > 0).where(p.tradable)
    wk = b.index[-1]
    assert b[wk] == pytest.approx(above.loc[wk].dropna().mean())


def test_expand_specs_names_and_validation():
    specs = expand_specs(
        {
            "mom": {"fn": "momentum", "params": {"lookback": [4, 12], "skip": [0, 1]}},
            "vol": {"fn": "realized_vol", "params": {"weeks": 12}, "transforms": ["log"]},
        }
    )
    assert [s.name for s in specs] == ["mom_4_0", "mom_4_1", "mom_12_0", "mom_12_1", "vol"]
    assert specs[-1].transforms == ("log",)
    with pytest.raises(ValueError, match="unknown fn"):
        expand_specs({"x": {"fn": "nope"}})
    with pytest.raises(ValueError, match="bad params"):
        expand_specs({"x": {"fn": "momentum", "params": {"window": 4}}})
    with pytest.raises(ValueError, match="unknown transform"):
        expand_specs({"x": {"fn": "momentum", "transforms": ["exp"]}})
    with pytest.raises(ValueError, match="duplicate"):
        expand_specs(
            {
                "a": {"fn": "momentum", "params": {"lookback": [4]}},
                "a_4": {"fn": "momentum"},
            }
        )


def test_market_symbols_skip_window_parameters():
    specs = expand_specs(
        {
            "vr": {"fn": "volume_ratio", "params": {"short": 4, "long": 52}},
            "b": {"fn": "beta"},
            "c": {"fn": "spread_return", "params": {"long": "TLT", "short": "SHY"}},
        }
    )
    assert market_symbols_needed(specs) == ["TLT", "SHY", "SPY"]


def test_stock_features_are_normalised_over_tradable_stocks_only(bars):
    p = bars.panel()
    specs = expand_specs(
        {"mom": {"fn": "momentum", "params": {"lookback": 4}}, "t": {"fn": "market_trend"}}
    )
    out = compute_features(p, specs, clip=None)
    mom = out["mom"]
    assert mom.where(~p.tradable).isna().all().all()
    row = mom.dropna(how="all").iloc[-1].dropna()
    assert row.mean() == pytest.approx(0, abs=1e-12) and row.std() == pytest.approx(1)
    assert isinstance(out["t"], pd.Series)


def _all_specs() -> list[FeatureSpec]:
    """Every configured feature plus every registered function with its defaults."""
    configured = load_modeling_config().features
    defaults = [FeatureSpec(f"default_{fn}", fn) for fn in FEATURES]
    return configured + defaults


@pytest.mark.parametrize("spec", _all_specs(), ids=lambda s: s.name)
def test_no_lookahead(bars, spec):
    """Changing prices and volumes after a date must not change any feature up to that date."""
    base = bars.panel()
    cutoff = base.weeks[len(base.weeks) * 2 // 3]
    rng = np.random.default_rng(1)
    later = bars.dates > cutoff
    shock = pd.DataFrame(
        rng.uniform(0.5, 2.0, size=bars.close.shape), bars.dates, bars.close.columns
    ).where(np.broadcast_to(later[:, None], bars.close.shape), 1.0)
    shocked = build_panel(
        bars.close * shock,
        bars.close_raw * shock,
        bars.volume * shock**2,
        bars.periods,
        bars.stocks,
        bars.market,
    )
    a = compute_feature(base, spec)
    b = compute_feature(shocked, spec)
    pd.testing.assert_index_equal(a.index, base.weeks)
    before = a.index <= cutoff
    assert a[before].notna().to_numpy().any(), "feature never has a value: test proves nothing"
    pd.testing.assert_frame_equal(
        pd.DataFrame(a[before]), pd.DataFrame(b[before]), check_exact=False, rtol=1e-9
    )
    assert not np.allclose(
        pd.DataFrame(a[~before]).fillna(0), pd.DataFrame(b[~before]).fillna(0)
    ), "the shock didn't reach the feature: test proves nothing"
