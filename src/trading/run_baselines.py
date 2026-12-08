"""Run the baseline strategies and compare them.

Run: uv run --env-file .env python -m trading.run_baselines

Strategies and their settings come from config.yaml `backtest.baselines`.
Metrics are reported from a common start: the first day on which every
strategy has finished its warm-up and holds a position, so the table compares
the same period. Equity curves and the summary are saved as Parquet in
data/processed/backtests/ (gitignored; rerun to regenerate).
"""

from collections.abc import Callable

import pandas as pd
import sqlalchemy as sa
import yaml

from trading.backtest import BacktestResult, run_backtest
from trading.config import CONFIG_PATH, ROOT, load_settings, require_env
from trading.data import load_prices
from trading.metrics import summarize
from trading.strategies import buy_and_hold, fixed_mix, top_momentum, trend

OUT_DIR = ROOT / "data" / "processed" / "backtests"
STRATEGIES: dict[str, Callable[..., pd.DataFrame]] = {
    "buy_and_hold": buy_and_hold,
    "fixed_mix": fixed_mix,
    "trend": trend,
    "top_momentum": top_momentum,
}


def load_backtest_config() -> dict:
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    return raw.get("backtest") or {}


def symbols_needed(baselines: dict) -> list[str]:
    syms: set[str] = set()
    for spec in baselines.values():
        params = spec.get("params", {})
        for key in ("symbol", "fallback"):
            if params.get(key):
                syms.add(params[key])
        syms.update(params.get("weights", {}))
        syms.update(params.get("symbols", []))
    return sorted(syms)


def resolve_params(params: dict, universe: dict[str, list[str]]) -> dict:
    """`symbols: universe.sectors` style references become the configured lists."""
    out = dict(params)
    ref = out.get("symbols")
    if isinstance(ref, str) and ref.startswith("universe."):
        out["symbols"] = universe[ref.removeprefix("universe.")]
    return out


def run_all(prices: pd.DataFrame, baselines: dict, cost_bps: float) -> dict[str, BacktestResult]:
    results = {}
    for name, spec in baselines.items():
        weights = STRATEGIES[spec["strategy"]](prices, **spec.get("params", {}))
        results[name] = run_backtest(prices, weights, cost_bps=cost_bps)
    return results


def common_start(results: dict[str, BacktestResult]) -> pd.Timestamp:
    """First day on which every strategy holds a position."""
    firsts = [r.weights.index[r.weights.sum(axis=1) > 0][0] for r in results.values()]
    return max(firsts)


def summary_table(results: dict[str, BacktestResult], start: pd.Timestamp) -> pd.DataFrame:
    return pd.DataFrame({name: summarize(r, start=start) for name, r in results.items()}).T


def format_table(table: pd.DataFrame) -> str:
    pct = ["total_return", "cagr", "volatility", "max_drawdown", "pct_invested"]
    shown = table[pct + ["sharpe", "calmar", "annual_turnover"]].astype(float)
    return shown.to_string(
        formatters={
            **{c: "{:.1%}".format for c in pct},
            "sharpe": "{:.2f}".format,
            "calmar": "{:.2f}".format,
            "annual_turnover": "{:.2f}x".format,
        }
    )


def main() -> None:
    settings = load_settings()
    cfg = load_backtest_config()
    baselines = {
        name: {**spec, "params": resolve_params(spec.get("params", {}), settings.universe)}
        for name, spec in cfg["baselines"].items()
    }
    cost = float(cfg.get("cost_bps", 5.0))
    engine = sa.create_engine(require_env("DATABASE_URL"))
    prices = load_prices(engine, symbols_needed(baselines), start=settings.start_date)

    results = run_all(prices, baselines, cost)
    start = common_start(results)
    table = summary_table(results, start)
    print(f"Baselines, {start.date()} to {prices.index[-1].date()}, cost {cost:g} bps per trade")
    print(format_table(table))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    equity = pd.DataFrame(
        {name: r.equity.loc[start:] / r.equity.loc[start] for name, r in results.items()}
    )
    equity.to_parquet(OUT_DIR / "baselines_equity.parquet")
    table.astype(str).to_parquet(OUT_DIR / "baselines_summary.parquet")
    print(f"\nSaved equity curves and summary to {OUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
