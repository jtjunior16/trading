"""Cross-validate a model and report how it would have done, 2019-2024 (validation years only).

Run: uv run --env-file .env python -m trading.modeling.run --model feature:mom_12_1
     (feature:mom_4:-1 flips the sign, e.g. to bet on reversal)

Needs the dataset (`python -m trading.modeling.dataset`). Reads config.yaml
`modeling.cv` and `modeling.evaluation`. Prints the IC table, decile returns and
a backtest of the top-N portfolio next to SPY and the top-50 12-1 momentum
baseline over the same dates, with a bootstrap interval and the deflated Sharpe
(trials = runs saved so far, a lower bound on variants tried). Saves
predictions and a summary to data/processed/experiments/<name>/ (gitignored).

Prices are cut the day before `test_start`, so the sealed test years can't
reach any number this prints.
"""

import argparse
import json
from dataclasses import dataclass
from datetime import date

import pandas as pd
import sqlalchemy as sa

from trading.backtest import BacktestResult, run_backtest
from trading.config import ROOT, load_settings, require_env
from trading.metrics import summarize
from trading.modeling.cv import walk_forward_splits
from trading.modeling.dataset import OUT_DIR as DATASET_DIR
from trading.modeling.dataset import feature_columns, load_modeling_config
from trading.modeling.evaluate import (
    decile_returns,
    ic_by_date,
    ic_summary,
    permutation_importance,
    prediction_weights,
)
from trading.modeling.features import FEATURES
from trading.modeling.models import cross_validate, make_model
from trading.modeling.stats import bootstrap_sharpe, deflated_sharpe
from trading.run_baselines import load_sp500_universe
from trading.strategies import buy_and_hold, top_momentum

EXPERIMENTS_DIR = ROOT / "data" / "processed" / "experiments"


@dataclass(frozen=True)
class CVSettings:
    first_valid_year: int = 2019
    window: str = "expanding"
    rolling_years: int | None = None
    embargo_weeks: int = 0


@dataclass(frozen=True)
class EvalSettings:
    top_n: int = 50
    holding_weeks: int = 4
    cost_bps: float = 5.0
    bootstrap_samples: int = 2000
    bootstrap_block_days: int = 21


def parse_settings(section: dict) -> tuple[CVSettings, EvalSettings]:
    return CVSettings(**(section.get("cv") or {})), EvalSettings(
        **(section.get("evaluation") or {})
    )


def load_dataset() -> pd.DataFrame:
    path = DATASET_DIR / "dataset.parquet"
    if not path.exists():
        raise SystemExit(f"{path} not found: run python -m trading.modeling.dataset first")
    return pd.read_parquet(path)


def backtests(
    weights: pd.DataFrame,
    engine: sa.Engine | None,
    start: date,
    cut_before: date | None,
    ev: EvalSettings,
    data=None,
) -> tuple[dict[str, BacktestResult], pd.Timestamp]:
    """The model's portfolio, SPY and top-50 momentum, and the model's first trading day.

    cut_before: drop prices from this date on (the test start, for validation
    runs); None keeps every price (only the one-time test-set run).
    data: (prices, universe) from `load_sp500_universe`, to reuse across runs;
    loaded from `engine` when omitted.
    """
    prices, u = data if data is not None else load_sp500_universe(engine, start, ["SPY"])
    if cut_before is not None:
        prices = prices.loc[: pd.Timestamp(cut_before) - pd.Timedelta(days=1)]
        assert prices.index.max() < pd.Timestamp(cut_before)
    weights = weights.reindex(columns=[c for c in weights.columns if c in prices.columns])
    kw = {"tradable": u.tradable, "delist_returns": u.delist_returns, "cost_bps": ev.cost_bps}
    results = {
        "model": run_backtest(prices, weights, **kw),
        "spy": run_backtest(prices, buy_and_hold(prices, "SPY"), cost_bps=ev.cost_bps),
        "momentum_top50": run_backtest(
            prices, top_momentum(prices, u.symbols, top=50, tradable=u.tradable), **kw
        ),
    }
    first_trade = prices.index[prices.index.searchsorted(weights.index[0], side="right")]
    return results, first_trade


FEATURE_SETS = ("all", "price", "fundamental")
CURVES_FILE = "curves.parquet"


def curves_frame(results: dict[str, BacktestResult], start: pd.Timestamp) -> pd.DataFrame:
    """Daily returns from the model's first trading day: model, spy, momentum_top50."""
    return pd.DataFrame({k: r.returns.loc[start:] for k, r in results.items()})


def select_features(columns: list[str], specs, which: str = "all") -> list[str]:
    """The dataset's feature columns in a set, by each feature function's group.

    price = price and market-wide features (the price-only models of #13-#19),
    leaving out sector-neutral versions, which need the SEC sector label;
    fundamental = fundamental features only.
    """
    if which == "all":
        return list(columns)
    info = {s.name: (FEATURES[s.fn].group, bool(s.neutral)) for s in specs}
    unknown = [c for c in columns if c not in info]
    if unknown:
        raise ValueError(f"dataset columns not in the feature config: {unknown}")
    if which == "price":
        return [c for c in columns if info[c][0] in ("price", "market") and not info[c][1]]
    return [c for c in columns if info[c][0] == "fundamental"]


def fold_importance(model, df: pd.DataFrame, features: list[str], fold) -> dict[str, pd.Series]:
    """Permutation importance on the fold's validation rows, plus the model's own measures."""
    va = df.iloc[fold.valid]
    X = va[features].set_axis(pd.DatetimeIndex(va["date"]), axis=0)
    out = {"permutation_ic_drop": permutation_importance(model, X, va["target"])}
    inner = getattr(model, "model", model)  # TunedModel wraps the fitted model
    if hasattr(inner, "importance"):
        out["model_importance"] = inner.importance()
    if hasattr(inner, "shap"):
        out["mean_abs_shap"] = inner.shap(X)
    print(f"\nFeature importance on the {fold.name} fold (top 10):")
    for name, s in out.items():
        print(f"  {name}: " + ", ".join(f"{k} {v:.4f}" for k, v in s.head(10).items()))
    return out


def trials_so_far() -> int:
    if not EXPERIMENTS_DIR.exists():
        return 1
    return sum(1 for p in EXPERIMENTS_DIR.iterdir() if (p / "summary.json").exists()) + 1


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="e.g. feature:mom_12_1 or feature:mom_4:-1")
    ap.add_argument("--name", help="experiment name (default: the model spec)")
    ap.add_argument(
        "--importance",
        action="store_true",
        help="print feature importance on the last fold (permutation, plus the model's own)",
    )
    ap.add_argument(
        "--features",
        choices=FEATURE_SETS,
        default="all",
        help="all; price (price and market-wide features); fundamental (fundamentals only)",
    )
    ap.add_argument(
        "--sector", action="store_true", help="give the model the sector label (lgbm only)"
    )
    ap.add_argument(
        "--no-trial",
        action="store_true",
        help="a reproduction check: save as result.json, not counted as a trial",
    )
    args = ap.parse_args(argv)
    if args.sector and not args.model.startswith("lgbm"):
        raise SystemExit("--sector is supported by lgbm only")
    name = args.name or args.model.replace(":", "_")

    cfg = load_modeling_config()
    cv, ev = parse_settings(cfg.raw)
    df = load_dataset()
    features = select_features(feature_columns(df), cfg.features, args.features)
    if args.sector:
        features = [*features, "sector"]
    folds = walk_forward_splits(
        df, cv.first_valid_year, None, cv.window, cv.rolling_years, cv.embargo_weeks
    )
    print(f"Model {args.model}: {len(folds)} folds, {len(features)} inputs ({args.features})")
    for f in folds:
        tr, va = df.iloc[f.train], df.iloc[f.valid]
        print(
            f"  valid {f.name}: train {tr.date.min().date()}..{tr.date.max().date()} "
            f"({len(tr):,} rows), valid {len(va):,} rows"
        )
    preds = cross_validate(make_model(args.model), df, features, folds)
    fitted = preds.attrs.pop("models", {})
    for fold, model in fitted.items():
        print(f"  fitted {fold}: {model!r}")

    importance = {}
    if args.importance and folds:
        importance = fold_importance(fitted[folds[-1].name], df, features, folds[-1])
    report(
        preds,
        name,
        cfg,
        ev,
        cut_before=cfg.test_start,
        count_trial=not args.no_trial,
        extra={
            "model": args.model,
            "features": args.features,
            "sector": args.sector,
            "inputs": features,
            "cv": cv.__dict__,
            "fitted": {fold: repr(m) for fold, m in fitted.items()},
            "importance": {k: v.round(6).to_dict() for k, v in importance.items()},
        },
    )


def report(
    preds: pd.DataFrame,
    name: str,
    cfg,
    ev: EvalSettings,
    cut_before: date | None,
    extra: dict | None = None,
    out_dir=None,
    count_trial: bool = True,
) -> dict:
    """Print and save IC, deciles and the backtest for out-of-sample predictions.

    preds: date, symbol, pred, target, fwd_ret (as `cross_validate` returns).
    cut_before: see `backtests`. Saves predictions.parquet and summary.json to
    `out_dir` (default experiments/<name>); a saved summary.json counts as a
    trial for the deflated Sharpe unless count_trial is False (it's then
    written as result.json).
    """
    ic = ic_by_date(preds)
    ics = ic_summary(ic, cfg.horizon)
    deciles = decile_returns(preds)
    print(
        f"\nIC mean {ics['ic_mean']:+.4f}  t {ics['ic_t']:+.2f} (Newey-West)  "
        f"hit rate {ics['ic_hit_rate']:.0%}  over {ics['weeks']} weeks"
    )
    print("IC by year: " + "  ".join(f"{y} {v:+.3f}" for y, v in ics["ic_by_year"].items()))
    print(
        f"Mean {cfg.horizon}-week return by decile (1 = lowest prediction): "
        + " ".join(f"{v:+.2%}" for v in deciles)
    )
    spread = float(deciles.iloc[-1] - deciles.iloc[0])
    print(f"Top minus bottom decile: {spread:+.2%} per {cfg.horizon} weeks")

    weights = prediction_weights(preds, ev.top_n, ev.holding_weeks)
    engine = sa.create_engine(require_env("DATABASE_URL"))
    results, start = backtests(weights, engine, load_settings().start_date, cut_before, ev)
    table = pd.DataFrame({k: summarize(r, start=start) for k, r in results.items()}).T
    print(f"\nBacktest {start.date()} to {table['end'].iloc[0]}, {ev.cost_bps:g} bps per trade:")
    shown = table[["cagr", "volatility", "sharpe", "max_drawdown", "annual_turnover"]].astype(float)
    print(
        shown.to_string(
            formatters={
                "cagr": "{:.1%}".format,
                "volatility": "{:.1%}".format,
                "sharpe": "{:.2f}".format,
                "max_drawdown": "{:.1%}".format,
                "annual_turnover": "{:.1f}x".format,
            }
        )
    )
    rets = results["model"].returns.loc[start:]
    boot = bootstrap_sharpe(rets, ev.bootstrap_samples, ev.bootstrap_block_days)
    excess = rets - results["spy"].returns.loc[start:]
    boot_x = bootstrap_sharpe(excess, ev.bootstrap_samples, ev.bootstrap_block_days)
    # A run that isn't a trial (the pre-registered test-set run) is judged as one try.
    n_trials = trials_so_far() if count_trial else 1
    dsr = deflated_sharpe(rets, n_trials)
    print(
        f"Sharpe {boot['sharpe']:.2f}, 95% interval {boot['low']:.2f} to {boot['high']:.2f}; "
        f"vs SPY (daily excess) {boot_x['sharpe']:+.2f}, interval {boot_x['low']:+.2f} to "
        f"{boot_x['high']:+.2f}"
    )
    print(
        f"Deflated Sharpe: P(true Sharpe > 0 | {n_trials} trials) = {dsr['dsr']:.2f} "
        f"(hurdle {dsr['hurdle_annual']:.2f})"
    )

    out = out_dir or EXPERIMENTS_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(out / "predictions.parquet", index=False)
    curves_frame(results, start).to_parquet(out / CURVES_FILE)
    summary = {
        **(extra or {}),
        "run_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "evaluation": ev.__dict__,
        "ic": ics,
        "deciles": deciles.to_dict(),
        "backtest": table.astype(str).to_dict(orient="index"),
        "bootstrap_sharpe": boot,
        "bootstrap_excess_vs_spy": boot_x,
        "deflated_sharpe": dsr,
    }
    fname = "summary.json" if count_trial else "result.json"
    (out / fname).write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved to {out.relative_to(ROOT)}")
    return summary


if __name__ == "__main__":
    main()
