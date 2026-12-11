"""Recreate daily return curves for runs saved before curves were stored.

Run: uv run --env-file .env python -m trading.modeling.rebuild [--force]

For each run folder in data/processed/experiments/ with saved predictions but
no curves.parquet, rebuild the portfolio from those predictions (staggered
top-N weights, the run's own evaluation settings) and backtest it with SPY and
top-50 momentum, exactly as `report` does. Nothing is refit and no prediction
changes, so this is not a new trial. Validation runs use prices cut before the
test start; the test-set run uses its own window.

Each rebuilt Sharpe and CAGR is checked against the run's saved summary; a
mismatch stops the command before anything is written for that run.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import sqlalchemy as sa

from trading.config import load_settings, require_env
from trading.metrics import summarize
from trading.modeling.dataset import load_modeling_config
from trading.modeling.evaluate import prediction_weights
from trading.modeling.run import (
    CURVES_FILE,
    EXPERIMENTS_DIR,
    EvalSettings,
    backtests,
    curves_frame,
)
from trading.modeling.stats import bootstrap_sharpe
from trading.run_baselines import load_sp500_universe

TOL = 1e-6


def summary_of(run: Path) -> dict | None:
    for name in ("summary.json", "result.json"):
        p = run / name
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return None


def runs_to_rebuild(root: Path, force: bool = False) -> list[Path]:
    out = []
    for run in sorted(p for p in root.iterdir() if p.is_dir()):
        if not (run / "predictions.parquet").exists() or summary_of(run) is None:
            continue
        if force or not (run / CURVES_FILE).exists():
            out.append(run)
    return out


def is_test_run(run: Path, summary: dict) -> bool:
    return run.name == "_test_run" or "test_start" in summary


def check(run: Path, summary: dict, results, start) -> None:
    """Stop if the rebuilt backtest doesn't match what the run saved."""
    got = summarize(results["model"], start=start)
    saved_cagr = float(summary["backtest"]["model"]["cagr"])
    sharpe = bootstrap_sharpe(results["model"].returns.loc[start:], samples=10)["sharpe"]
    saved_sharpe = summary["bootstrap_sharpe"]["sharpe"]
    if abs(got["cagr"] - saved_cagr) > TOL or abs(sharpe - saved_sharpe) > TOL:
        raise SystemExit(
            f"{run.name}: rebuilt CAGR {got['cagr']:.6f} / Sharpe {sharpe:.6f} differ from saved "
            f"{saved_cagr:.6f} / {saved_sharpe:.6f}; nothing written for this run"
        )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="rebuild runs that already have curves")
    args = ap.parse_args(argv)
    runs = runs_to_rebuild(EXPERIMENTS_DIR, args.force)
    if not runs:
        print("Every run already has curves.")
        return
    cfg = load_modeling_config()
    engine = sa.create_engine(require_env("DATABASE_URL"))
    start = load_settings().start_date
    data = load_sp500_universe(engine, start, ["SPY"])
    for run in runs:
        summary = summary_of(run)
        ev = EvalSettings(**summary["evaluation"])
        preds = pd.read_parquet(run / "predictions.parquet")
        weights = prediction_weights(preds, ev.top_n, ev.holding_weeks)
        cut = None if is_test_run(run, summary) else cfg.test_start
        results, first = backtests(weights, None, start, cut, ev, data=data)
        check(run, summary, results, first)
        curves_frame(results, first).to_parquet(run / CURVES_FILE)
        last = results["model"].returns.index[-1].date()
        print(f"  {run.name}: curves saved ({first.date()} to {last})")
    print(f"Rebuilt {len(runs)} runs; every one matched its saved CAGR and Sharpe.")


if __name__ == "__main__":
    main()
