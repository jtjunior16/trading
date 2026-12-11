"""Ensembles built from the members' saved out-of-sample predictions.

Run: uv run --env-file .env python -m trading.modeling.ensemble --method mean
     (members default to composite, ols, lgbm, mlp: run each with
     `python -m trading.modeling.run --model <spec>` first)

Each member's predictions are ranked across stocks within each week (centred,
-0.5 to 0.5), so members on different scales count equally. Then:
- mean: the plain average of the members' ranks.
- stacked: for each validation year, non-negative weights (summing to 1) from
  a regression of the target on the members' ranks, fitted only on earlier
  years' out-of-sample predictions. The first year has no history and uses
  equal weights. No member is refit, and no year's weights see that year.

Pre-registered (docs/decisions.md): stacking is preferred only if it beats the
mean by more than 0.005 in validation IC and has a higher Sharpe.
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

MEMBERS = ("composite", "ols", "lgbm", "mlp")
STACK_MIN_IC_GAIN = 0.005


def rank_within_date(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Centred percentile rank of each column within each date."""
    return df.groupby("date")[cols].rank(pct=True) - 0.5


def load_members(names: list[str], experiments_dir) -> pd.DataFrame:
    """date, symbol, target, fwd_ret, and one column per member's prediction."""
    merged = None
    for name in names:
        path = experiments_dir / name / "predictions.parquet"
        if not path.exists():
            raise SystemExit(f"{path} not found: run python -m trading.modeling.run --model {name}")
        p = pd.read_parquet(path)[["date", "symbol", "target", "fwd_ret", "pred"]]
        p = p.rename(columns={"pred": name})
        if merged is None:
            merged = p
        else:
            merged = merged.merge(p[["date", "symbol", name]], on=["date", "symbol"], how="inner")
    return merged


def stack_weights(ranks: pd.DataFrame, target: pd.Series) -> np.ndarray:
    """Non-negative weights summing to 1 (equal weights if the fit gives all zeros)."""
    reg = LinearRegression(positive=True, fit_intercept=False)
    w = reg.fit(ranks.to_numpy(), np.asarray(target, dtype=float)).coef_
    return w / w.sum() if w.sum() > 0 else np.full(ranks.shape[1], 1 / ranks.shape[1])


def blend(
    df: pd.DataFrame, members: list[str], method: str = "mean"
) -> tuple[pd.DataFrame, dict[int, dict[str, float]]]:
    """Blended predictions (date, symbol, fold, pred, target, fwd_ret) and the weights per year."""
    ranks = rank_within_date(df, members)
    years = pd.DatetimeIndex(df["date"]).year
    equal = np.full(len(members), 1 / len(members))
    weights: dict[int, np.ndarray] = {}
    if method == "mean":
        weights = {int(y): equal for y in sorted(years.unique())}
    elif method == "stacked":
        for y in sorted(years.unique()):
            past = np.asarray(years < y)
            weights[int(y)] = (
                stack_weights(ranks[past], df["target"][past]) if past.any() else equal
            )
    else:
        raise ValueError(f"method must be mean or stacked, got {method!r}")
    w_rows = np.vstack([weights[int(y)] for y in years])
    pred = (ranks.to_numpy() * w_rows).sum(axis=1)
    out = pd.DataFrame(
        {
            "date": df["date"].to_numpy(),
            "symbol": df["symbol"].to_numpy(),
            "fold": years.astype(str),
            "pred": pred,
            "target": df["target"].to_numpy(),
            "fwd_ret": df["fwd_ret"].to_numpy(),
        }
    )
    named = {y: dict(zip(members, map(float, w), strict=True)) for y, w in weights.items()}
    return out, named


def choose_method(mean_summary: dict, stacked_summary: dict) -> str:
    """The pre-registered rule: stacked only if clearly better on validation."""
    gain = stacked_summary["ic"]["ic_mean"] - mean_summary["ic"]["ic_mean"]
    better_sharpe = (
        stacked_summary["bootstrap_sharpe"]["sharpe"] > mean_summary["bootstrap_sharpe"]["sharpe"]
    )
    return "stacked" if gain > STACK_MIN_IC_GAIN and better_sharpe else "mean"


def main(argv: list[str] | None = None) -> None:
    from trading.modeling.dataset import load_modeling_config
    from trading.modeling.run import EXPERIMENTS_DIR, parse_settings, report

    ap = argparse.ArgumentParser(description="Blend saved member predictions and score them.")
    ap.add_argument("--members", default=",".join(MEMBERS))
    ap.add_argument("--method", choices=["mean", "stacked"], default="mean")
    ap.add_argument("--name", help="experiment name (default: ensemble_<method>)")
    args = ap.parse_args(argv)
    members = args.members.split(",")
    cfg = load_modeling_config()
    _, ev = parse_settings(cfg.raw)
    df = load_members(members, EXPERIMENTS_DIR)
    preds, weights = blend(df, members, args.method)
    print(f"Ensemble ({args.method}) of {members}: {len(preds):,} rows")
    corr = rank_within_date(df, members).corr()
    print("Correlation of member ranks:\n" + corr.round(2).to_string())
    for y, w in weights.items():
        print(f"  weights {y}: " + ", ".join(f"{k} {v:.2f}" for k, v in w.items()))
    report(
        preds,
        args.name or f"ensemble_{args.method}",
        cfg,
        ev,
        cut_before=cfg.test_start,
        extra={
            "model": f"ensemble:{args.method}",
            "members": members,
            "weights": weights,
            "member_rank_correlation": corr.round(4).to_dict(),
        },
    )


if __name__ == "__main__":
    main()
