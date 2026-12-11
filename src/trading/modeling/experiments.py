"""Read every saved model run into tidy tables, for the dashboard and reports.

A run folder in data/processed/experiments/ holds predictions.parquet,
curves.parquet (daily returns: model, spy, momentum_top50) and a summary:
- summary.json: a scored trial (counts toward the deflated Sharpe),
- result.json: not a trial: a reproduction check (`_check_*`) or the one-time
  test-set run (`_test_run`).
Folders without predictions (e.g. `_screen`, the feature screen) aren't runs.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from trading.modeling.evaluate import ic_by_date
from trading.modeling.stats import TRADING_DAYS, expected_max_sharpe

FAMILIES = {
    "feature": "single feature",
    "composite": "composite",
    "ols": "linear",
    "ridge": "linear",
    "lasso": "linear",
    "enet": "linear",
    "rf": "trees",
    "lgbm": "trees",
    "mlp": "neural net",
    "ensemble": "ensemble",
}
LEADERBOARD_COLUMNS = [
    "run",
    "kind",
    "family",
    "model",
    "feature_set",
    "sector",
    "ic_mean",
    "ic_t",
    "ic_hit_rate",
    "years_positive",
    "spread",
    "cagr",
    "volatility",
    "sharpe",
    "sharpe_low",
    "sharpe_high",
    "max_drawdown",
    "annual_turnover",
    "excess_sharpe",
    "dsr",
    "trials_at_run",
    "start",
    "end",
    "run_at",
]


@dataclass(frozen=True)
class Run:
    name: str
    path: Path
    kind: str  # trial, check or test
    summary: dict


def _read_summary(path: Path) -> tuple[str, dict] | None:
    if (path / "summary.json").exists():
        return "trial", json.loads((path / "summary.json").read_text(encoding="utf-8"))
    if (path / "result.json").exists():
        kind = "test" if path.name == "_test_run" else "check"
        return kind, json.loads((path / "result.json").read_text(encoding="utf-8"))
    return None


def list_runs(root: Path) -> list[Run]:
    out = []
    if not root.exists():
        return out
    for p in sorted(x for x in root.iterdir() if x.is_dir()):
        if not (p / "predictions.parquet").exists():
            continue
        read = _read_summary(p)
        if read:
            out.append(Run(p.name, p, read[0], read[1]))
    return out


def family_of(model: str) -> str:
    return FAMILIES.get(str(model).split(":")[0], "other")


def _feature_set(summary: dict, by_name: dict[str, dict]) -> str:
    """The run's input set; runs before #22 had price features only."""
    if "features" in summary:
        return summary["features"]
    members = summary.get("members")
    if members:
        sets = {_feature_set(by_name[m], by_name) for m in members if m in by_name}
        return "all" if "all" in sets else (sets.pop() if len(sets) == 1 else "mixed")
    return "price"


def _row(run: Run, by_name: dict[str, dict]) -> dict:
    s = run.summary
    model = s["backtest"]["model"]
    deciles = list(s.get("deciles", {}).values())
    by_year = s["ic"].get("ic_by_year", {})
    return {
        "run": run.name,
        "kind": run.kind,
        "family": family_of(s.get("model", "")),
        "model": s.get("model", ""),
        "feature_set": _feature_set(s, by_name),
        "sector": bool(s.get("sector", False)),
        "ic_mean": s["ic"]["ic_mean"],
        "ic_t": s["ic"]["ic_t"],
        "ic_hit_rate": s["ic"]["ic_hit_rate"],
        "years_positive": f"{sum(v > 0 for v in by_year.values())}/{len(by_year)}",
        "spread": deciles[-1] - deciles[0] if deciles else np.nan,
        "cagr": float(model["cagr"]),
        "volatility": float(model["volatility"]),
        "sharpe": s["bootstrap_sharpe"]["sharpe"],
        "sharpe_low": s["bootstrap_sharpe"]["low"],
        "sharpe_high": s["bootstrap_sharpe"]["high"],
        "max_drawdown": float(model["max_drawdown"]),
        "annual_turnover": float(model["annual_turnover"]),
        "excess_sharpe": s["bootstrap_excess_vs_spy"]["sharpe"],
        "dsr": s["deflated_sharpe"]["dsr"],
        "trials_at_run": s["deflated_sharpe"]["n_trials"],
        "start": model["start"],
        "end": model["end"],
        "run_at": s.get("run_at"),
    }


def leaderboard(runs: list[Run]) -> pd.DataFrame:
    """One row per run, in LEADERBOARD_COLUMNS order, best validation Sharpe first."""
    by_name = {r.name: r.summary for r in runs}
    df = pd.DataFrame([_row(r, by_name) for r in runs], columns=LEADERBOARD_COLUMNS)
    return df.sort_values("sharpe", ascending=False, ignore_index=True)


def references(runs: list[Run], kind: str = "trial") -> pd.DataFrame:
    """SPY and top-50 momentum over the same window as the runs of `kind` (latest run)."""
    pool = [r for r in runs if r.kind == kind]
    if not pool:
        return pd.DataFrame()
    latest = max(pool, key=lambda r: r.summary.get("run_at") or "")
    rows = []
    for key, label in (("spy", "SPY (buy and hold)"), ("momentum_top50", "Top-50 momentum")):
        b = latest.summary["backtest"].get(key)
        if b:
            rows.append(
                {
                    "run": label,
                    "cagr": float(b["cagr"]),
                    "volatility": float(b["volatility"]),
                    "sharpe": float(b["sharpe"]),
                    "max_drawdown": float(b["max_drawdown"]),
                    "annual_turnover": float(b["annual_turnover"]),
                    "start": b["start"],
                    "end": b["end"],
                }
            )
    return pd.DataFrame(rows)


def yearly_ic(runs: list[Run]) -> pd.DataFrame:
    """run, year, ic."""
    rows = [
        (r.name, int(y), v) for r in runs for y, v in r.summary["ic"].get("ic_by_year", {}).items()
    ]
    return pd.DataFrame(rows, columns=["run", "year", "ic"])


def deciles(runs: list[Run]) -> pd.DataFrame:
    """run, decile (1 = lowest prediction), mean forward return."""
    rows = [(r.name, int(d), v) for r in runs for d, v in r.summary.get("deciles", {}).items()]
    return pd.DataFrame(rows, columns=["run", "decile", "mean_fwd_ret"])


def curves(run: Run) -> pd.DataFrame:
    """Daily returns (model, spy, momentum_top50); empty if the run has none saved."""
    p = run.path / "curves.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def equity(returns: pd.DataFrame) -> pd.DataFrame:
    """Growth of $1 from daily returns."""
    return (1 + returns.fillna(0)).cumprod()


def drawdown(eq: pd.DataFrame) -> pd.DataFrame:
    return eq / eq.cummax() - 1


def predictions(run: Run) -> pd.DataFrame:
    return pd.read_parquet(run.path / "predictions.parquet")


def weekly_ic(run: Run) -> pd.Series:
    return ic_by_date(predictions(run))


def prediction_correlation(runs: list[Run]) -> pd.DataFrame:
    """Correlation of the runs' within-week prediction ranks, on the rows they share."""
    merged = None
    for r in runs:
        p = predictions(r)[["date", "symbol", "pred"]].rename(columns={"pred": r.name})
        merged = p if merged is None else merged.merge(p, on=["date", "symbol"])
    if merged is None or merged.empty:
        return pd.DataFrame()
    names = [r.name for r in runs]
    ranks = merged.groupby("date")[names].rank(pct=True)
    return ranks.corr()


def fitted(run: Run) -> dict[str, str]:
    return run.summary.get("fitted", {})


def importance(run: Run) -> dict[str, pd.Series]:
    return {k: pd.Series(v) for k, v in run.summary.get("importance", {}).items()}


def trial_state(runs: list[Run], days: int | None = None) -> dict:
    """Trials so far and the Sharpe a best-of-N run would reach by luck alone.

    days: length of the validation window in trading days (default: from the
    latest trial's curves, else about six years).
    """
    trials = [r for r in runs if r.kind == "trial"]
    n = len(trials)
    if days is None:
        latest = max(trials, key=lambda r: r.summary.get("run_at") or "", default=None)
        c = curves(latest) if latest else pd.DataFrame()
        days = len(c) if len(c) else 6 * TRADING_DAYS
    hurdle = expected_max_sharpe(n, 1 / max(days - 1, 1)) * math.sqrt(TRADING_DAYS) if n else 0.0
    test = next((r for r in runs if r.kind == "test"), None)
    return {
        "trials": n,
        "hurdle_sharpe": hurdle,
        "validation_days": days,
        "test_used": test is not None,
        "test_run_at": test.summary.get("run_at") if test else None,
    }


def screen(root: Path) -> dict:
    """The feature screen's saved outputs (empty until `trading.modeling.screen` has run)."""
    d = root / "_screen"
    out: dict = {}
    if (d / "screen.json").exists():
        out = json.loads((d / "screen.json").read_text(encoding="utf-8"))
    if (d / "weekly_ic.parquet").exists():
        out["weekly_ic"] = pd.read_parquet(d / "weekly_ic.parquet")
    if (d / "rank_correlation.parquet").exists():
        out["rank_correlation"] = pd.read_parquet(d / "rank_correlation.parquet")
    return out
