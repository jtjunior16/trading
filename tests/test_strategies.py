"""Baseline strategies and runner helpers on small synthetic price tables."""

import numpy as np
import pandas as pd
import pytest

from trading.backtest import run_backtest
from trading.run_baselines import (
    common_start,
    load_backtest_config,
    resolve_params,
    run_all,
    symbols_needed,
)
from trading.strategies import (
    buy_and_hold,
    fixed_mix,
    momentum_scores,
    top_momentum,
    trend,
)

DATES = pd.bdate_range("2020-01-01", periods=300)


def prices(**cols):
    return pd.DataFrame(cols, index=DATES, dtype=float)


def test_buy_and_hold_matches_price_ratio():
    p = prices(SPY=np.linspace(100, 150, len(DATES)), IEF=100.0)
    w = buy_and_hold(p, "SPY")
    assert w.shape == (1, 1) and w.index[0] == DATES[0]
    eq = run_backtest(p, w, cost_bps=0).equity
    assert eq.iloc[-1] == pytest.approx(p.SPY.iloc[-1] / p.SPY.iloc[1])  # bought on day 2


def test_fixed_mix_monthly_rows_and_waits_for_all_prices():
    spy = np.full(len(DATES), 100.0)
    ief = spy.copy()
    ief[:30] = np.nan  # IEF starts later
    w = fixed_mix(prices(SPY=spy, IEF=ief), {"SPY": 0.6, "IEF": 0.4}, "ME")
    last_per_month = DATES.to_series().groupby(DATES.to_period("M")).max()
    assert list(w.index) == list(last_per_month)  # last trading day of each month
    assert w.iloc[0].sum() == 0.0  # January: IEF not yet priced
    assert w.iloc[2].tolist() == [0.6, 0.4]


def test_fixed_mix_rejects_leverage():
    with pytest.raises(ValueError):
        fixed_mix(prices(A=1.0, B=1.0), {"A": 0.7, "B": 0.5})


def test_trend_switches_to_fallback_below_average():
    up = np.linspace(100, 200, 250)
    down = np.linspace(200, 120, len(DATES) - 250)
    p = prices(SPY=np.concatenate([up, down]), SHY=100.0)
    w = trend(p, "SPY", window=50, fallback="SHY", rebalance="ME")
    assert w.iloc[0].sum() == 0.0  # warm-up: no 50-day average yet
    assert w.loc[w.index < DATES[250]].iloc[-1].tolist() == [1.0, 0.0]  # rising: in SPY
    assert w.iloc[-1].tolist() == [0.0, 1.0]  # falling: in SHY
    assert trend(p, "SPY", 50, None).iloc[-1].sum() == 0.0  # no fallback: cash


def test_trend_uses_only_past_prices():
    """Changing prices after a date can't change the signal on that date."""
    base = np.linspace(100, 200, len(DATES))
    p1, p2 = prices(SPY=base, SHY=100.0), prices(SPY=base, SHY=100.0)
    p2.iloc[200:, 0] = 1.0
    w1, w2 = trend(p1, window=50), trend(p2, window=50)
    cut = DATES[199]
    pd.testing.assert_frame_equal(w1.loc[:cut], w2.loc[:cut])


def test_momentum_scores_skip_recent_month():
    p = prices(A=np.arange(1, len(DATES) + 1))
    s = momentum_scores(p, lookback=252, skip=21)
    i = 260
    assert s.A.iloc[i] == pytest.approx(p.A.iloc[i - 21] / p.A.iloc[i - 252] - 1)
    assert s.A.iloc[251] != s.A.iloc[251]  # NaN before a full lookback


def test_top_momentum_picks_leaders_and_skips_short_histories():
    n = len(DATES)
    p = prices(
        FAST=np.linspace(100, 300, n),
        MID=np.linspace(100, 200, n),
        SLOW=np.linspace(100, 110, n),
        NEW=np.r_[np.full(200, np.nan), np.linspace(100, 1000, n - 200)],
    )
    w = top_momentum(p, ["FAST", "MID", "SLOW", "NEW"], lookback=100, skip=5, top=2)
    last = w.iloc[-1]
    assert last.to_dict() == {"FAST": 0.5, "MID": 0.5, "SLOW": 0.0, "NEW": 0.0}
    assert (w.sum(axis=1) <= 1.0 + 1e-12).all()


def test_runner_helpers():
    baselines = {
        "bh": {"strategy": "buy_and_hold", "params": {"symbol": "SPY"}},
        "trend": {
            "strategy": "trend",
            "params": {"symbol": "SPY", "window": 50, "fallback": "SHY"},
        },
        "mix": {"strategy": "fixed_mix", "params": {"weights": {"SPY": 0.5, "IEF": 0.5}}},
    }
    assert symbols_needed(baselines) == ["IEF", "SHY", "SPY"]
    p = prices(SPY=np.linspace(100, 150, len(DATES)), SHY=100.0, IEF=100.0)
    results = run_all(p, baselines, cost_bps=5)
    assert set(results) == {"bh", "trend", "mix"}
    # The trend strategy holds nothing until its 50-day average exists.
    assert common_start(results) > DATES[49]


def test_resolve_universe_reference():
    universe = {"sectors": ["XLK", "XLF"]}
    assert resolve_params({"symbols": "universe.sectors", "top": 1}, universe) == {
        "symbols": ["XLK", "XLF"],
        "top": 1,
    }


def test_project_baselines_config():
    cfg = load_backtest_config()
    assert cfg["cost_bps"] == 5
    names = {spec["strategy"] for spec in cfg["baselines"].values()}
    assert names == {"buy_and_hold", "fixed_mix", "trend", "top_momentum"}
    # YAML 1.1 reads bare `off`/`on`/`yes` keys as booleans: parameter names must be strings.
    for spec in cfg["baselines"].values():
        assert all(isinstance(k, str) for k in spec.get("params", {}))
