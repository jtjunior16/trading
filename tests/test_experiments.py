"""Experiment store: loading runs, the leaderboard, trial counting, curves and rebuild checks."""

import json

import numpy as np
import pandas as pd
import pytest

from trading.backtest import run_backtest
from trading.metrics import summarize
from trading.modeling import experiments as ex
from trading.modeling.rebuild import check, is_test_run, runs_to_rebuild


def summary(model="ols", sharpe=0.7, cagr=0.15, n_trials=1, **extra):
    bt = {
        "cagr": str(cagr),
        "volatility": "0.2",
        "sharpe": str(sharpe),
        "max_drawdown": "-0.3",
        "annual_turnover": "10.0",
        "start": "2019-01-07",
        "end": "2024-12-31",
    }
    return {
        "model": model,
        "run_at": "2026-12-10T10:00:00",
        "evaluation": {"top_n": 50, "holding_weeks": 4, "cost_bps": 5,
                       "bootstrap_samples": 10, "bootstrap_block_days": 21},
        "ic": {"ic_mean": 0.02, "ic_t": 1.5, "ic_hit_rate": 0.55,
               "ic_by_year": {"2019": 0.03, "2020": -0.01}},
        "deciles": {"1": 0.01, "10": 0.015},
        "backtest": {"model": bt, "spy": {**bt, "cagr": "0.168"}, "momentum_top50": bt},
        "bootstrap_sharpe": {"sharpe": sharpe, "low": -0.1, "high": 1.5},
        "bootstrap_excess_vs_spy": {"sharpe": 0.05},
        "deflated_sharpe": {"dsr": 0.6, "n_trials": n_trials},
        **extra,
    }  # fmt: skip


def make_run(root, name, file="summary.json", curves=True, **kw):
    d = root / name
    d.mkdir()
    (d / file).write_text(json.dumps(summary(**kw)))
    preds = pd.DataFrame(
        {"date": pd.to_datetime(["2019-01-04"] * 4), "symbol": list("ABCD"),
         "pred": [1.0, 2.0, 3.0, 4.0], "target": [-0.2, 0.1, 0.0, 0.3], "fwd_ret": 0.0}
    )  # fmt: skip
    preds.to_parquet(d / "predictions.parquet")
    if curves:
        idx = pd.bdate_range("2019-01-07", periods=300)
        pd.DataFrame({"model": 0.001, "spy": 0.0005, "momentum_top50": 0.0}, index=idx).to_parquet(
            d / "curves.parquet"
        )
    return d


@pytest.fixture
def root(tmp_path):
    make_run(tmp_path, "ols", model="ols", n_trials=1)
    make_run(tmp_path, "mlp_fund", model="mlp", sharpe=0.9, n_trials=2, features="all")
    make_run(tmp_path, "ens", model="ensemble:mean", n_trials=3, members=["ols", "mlp_fund"])
    make_run(tmp_path, "_check_ols", file="result.json", model="ols")
    make_run(tmp_path, "_test_run", file="result.json", model="ensemble:mean", curves=False,
             test_start="2025-01-01")  # fmt: skip
    (tmp_path / "_screen").mkdir()  # not a run: no predictions
    return tmp_path


def test_runs_and_kinds(root):
    runs = {r.name: r.kind for r in ex.list_runs(root)}
    assert runs == {"_check_ols": "check", "_test_run": "test", "ens": "trial",
                    "mlp_fund": "trial", "ols": "trial"}  # fmt: skip


def test_leaderboard_columns_families_and_feature_sets(root):
    lb = ex.leaderboard(ex.list_runs(root)).set_index("run")
    assert list(lb.reset_index().columns) == ex.LEADERBOARD_COLUMNS
    assert lb.loc["ols", "family"] == "linear" and lb.loc["mlp_fund", "family"] == "neural net"
    assert lb.loc["ols", "feature_set"] == "price"  # runs before feature sets existed
    assert lb.loc["ens", "feature_set"] == "all"  # from its members
    assert lb.loc["ols", "years_positive"] == "1/2"
    assert lb.loc["ols", "spread"] == pytest.approx(0.005)
    assert lb.index[0] == "mlp_fund"  # highest Sharpe first


def test_trial_state_counts_only_trials(root):
    state = ex.trial_state(ex.list_runs(root))
    assert state["trials"] == 3 and state["test_used"] is True
    assert state["validation_days"] == 300 and state["hurdle_sharpe"] > 0


def test_references_and_curves(root):
    runs = ex.list_runs(root)
    ref = ex.references(runs)
    assert ref["run"].tolist() == ["SPY (buy and hold)", "Top-50 momentum"]
    assert ref.loc[0, "cagr"] == pytest.approx(0.168)
    by = {r.name: r for r in runs}
    eq = ex.equity(ex.curves(by["ols"]))
    assert eq["model"].iloc[-1] == pytest.approx(1.001**300)
    assert ex.curves(by["_test_run"]).empty
    dd = ex.drawdown(pd.DataFrame({"m": [1.0, 1.2, 0.9, 1.3]}))
    assert dd["m"].tolist() == pytest.approx([0, 0, -0.25, 0])


def test_yearly_ic_deciles_and_prediction_correlation(root):
    runs = ex.list_runs(root)
    yic = ex.yearly_ic(runs)
    assert set(yic.columns) == {"run", "year", "ic"} and len(yic) == 2 * len(runs)
    assert ex.deciles(runs)["decile"].tolist()[:2] == [1, 10]
    by = {r.name: r for r in runs}
    corr = ex.prediction_correlation([by["ols"], by["mlp_fund"]])
    assert corr.loc["ols", "mlp_fund"] == pytest.approx(1.0)


def test_rebuild_targets_runs_without_curves(root):
    names = [p.name for p in runs_to_rebuild(root)]
    assert names == ["_test_run"]
    assert len(runs_to_rebuild(root, force=True)) == 5
    assert is_test_run(root / "_test_run", {"test_start": "2025-01-01"})
    assert not is_test_run(root / "ols", {})


def test_rebuild_check_stops_on_a_mismatch(tmp_path):
    idx = pd.bdate_range("2019-01-01", periods=300)
    prices = pd.DataFrame(
        {"A": 100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.01, 300)))}, index=idx
    )  # noqa: E501
    res = {"model": run_backtest(prices, pd.DataFrame({"A": [1.0]}, index=[idx[0]]), cost_bps=0)}
    start = idx[1]
    s = summarize(res["model"], start=start)
    from trading.modeling.stats import bootstrap_sharpe

    sharpe = bootstrap_sharpe(res["model"].returns.loc[start:], samples=10)["sharpe"]
    good = {"backtest": {"model": {"cagr": str(s["cagr"])}}, "bootstrap_sharpe": {"sharpe": sharpe}}
    check(tmp_path, good, res, start)  # matches: no error
    bad = {
        "backtest": {"model": {"cagr": str(s["cagr"] + 0.01)}},
        "bootstrap_sharpe": {"sharpe": sharpe},
    }  # noqa: E501
    with pytest.raises(SystemExit, match="differ from saved"):
        check(tmp_path, bad, res, start)
