"""Baseline strategies and runner helpers on small synthetic price tables."""

import numpy as np
import pandas as pd
import pytest

from trading.backtest import run_backtest
from trading.run_baselines import (
    STOCK_UNIVERSES,
    StockUniverse,
    common_start,
    load_backtest_config,
    resolve_params,
    run_all,
    stock_universes_needed,
    symbols_needed,
)
from trading.strategies import (
    buy_and_hold,
    eligible,
    equal_weight,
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
    assert names == {"buy_and_hold", "fixed_mix", "trend", "top_momentum", "equal_weight"}
    for spec in cfg["baselines"].values():
        assert spec.get("universe") in (None, *STOCK_UNIVERSES)
    # YAML 1.1 reads bare `off`/`on`/`yes` keys as booleans: parameter names must be strings.
    for spec in cfg["baselines"].values():
        assert all(isinstance(k, str) for k in spec.get("params", {}))


def members(**cols):
    """Tradable table: each column True from its (start, end) row positions, [start, end)."""
    mask = pd.DataFrame(False, index=DATES, columns=list(cols))
    for sym, (start, end) in cols.items():
        mask.iloc[start:end, mask.columns.get_loc(sym)] = True
    return mask


def test_eligible_needs_price_and_membership():
    p = prices(A=np.r_[np.full(10, np.nan), np.ones(len(DATES) - 10)], B=1.0)
    ok = eligible(p, tradable=members(A=(0, 300), B=(5, 20)))
    assert ok.A.tolist()[:12] == [False] * 10 + [True] * 2  # no price before day 10
    assert ok.B.sum() == 15  # member days 5-19 only
    assert eligible(p).B.all()  # no tradable table: priced is enough


def test_equal_weight_over_members_each_month():
    p = prices(A=1.0, B=1.0, C=1.0)
    p.iloc[150:, 2] = np.nan  # C's history ends (delisted)
    t = members(A=(0, 300), B=(60, 300), C=(0, 300))
    w = equal_weight(p, tradable=t)
    jan, apr, last = w.iloc[0], w.iloc[3], w.iloc[-1]
    assert jan.to_dict() == {"A": 0.5, "B": 0.0, "C": 0.5}  # B joins in late March
    assert apr.tolist() == pytest.approx([1 / 3] * 3)
    assert last.to_dict() == {"A": 0.5, "B": 0.5, "C": 0.0}  # C no longer priced
    assert w.sum(axis=1).tolist() == pytest.approx([1.0] * len(w))
    assert equal_weight(p, tradable=members(A=(0, 0), B=(0, 0), C=(0, 0))).sum().sum() == 0.0


def test_top_momentum_skips_non_members():
    n = len(DATES)
    p = prices(
        FAST=np.linspace(100, 300, n), MID=np.linspace(100, 200, n), SLOW=np.linspace(100, 110, n)
    )
    t = members(FAST=(0, 200), MID=(0, 300), SLOW=(0, 300))  # FAST leaves the index
    w = top_momentum(p, lookback=100, skip=5, top=2, tradable=t)  # symbols=None: all columns
    assert w.iloc[-1].to_dict() == {"FAST": 0.0, "MID": 0.5, "SLOW": 0.5}
    assert w.loc[DATES[150] : DATES[190]].iloc[-1].FAST == 0.5  # a member then, and the leader


def test_run_all_stock_universe_uses_membership_and_delisting_returns():
    p = prices(A=100.0, B=100.0, SPY=100.0)
    p.iloc[100:, 1] = np.nan  # B's history ends after day 99
    u = StockUniverse(
        symbols=["A", "B"],
        tradable=members(A=(0, 300), B=(0, 300)),
        delist_returns=pd.Series({"B": 0.10}),  # acquired at a 10% premium
    )
    baselines = {"ew": {"strategy": "equal_weight", "universe": "sp500", "params": {}}}
    assert stock_universes_needed(baselines) == {"sp500"}
    res = run_all(p, baselines, cost_bps=0, universes={"sp500": u})["ew"]
    assert res.weights.SPY.sum() == 0.0  # only the universe's symbols are bought
    assert res.delistings.symbol.tolist() == ["B"]
    assert res.delistings.delist_return.iloc[0] == pytest.approx(0.10)
    assert res.equity.iloc[-1] == pytest.approx(1.05)  # half the book gained 10%


def test_unknown_stock_universe_rejected():
    with pytest.raises(ValueError):
        stock_universes_needed({"x": {"strategy": "equal_weight", "universe": "nasdaq"}})
