"""The one-time test-set run: the chosen ensemble on 2025-01-01 onwards.

Run: uv run --env-file .env python -m trading.modeling.final_test

Each member is refit on every train-split row (2016 to late 2024; gap rows
are left out because their targets end in 2025), predicts the test rows, and
the members are blended with the method chosen on validation (mean by
default; stacked uses weights fitted on all the validation-year
out-of-sample predictions). The blend goes through the same report as the
validation runs, but on prices that include the test period.

This is meant to run once. It writes data/processed/experiments/_test_run/
and refuses to run while that folder holds a result: a test set that is
looked at, tweaked against and looked at again is no longer a test.
"""

import argparse
from collections.abc import Callable

import numpy as np
import pandas as pd

from trading.modeling.dataset import feature_columns, load_modeling_config
from trading.modeling.ensemble import MEMBERS, load_members, rank_within_date, stack_weights
from trading.modeling.models import make_model

MARKER = "result.json"


def already_run(out_dir) -> bool:
    return (out_dir / MARKER).exists()


def fit_and_predict_test(
    df: pd.DataFrame, features: list[str], factories: dict[str, Callable]
) -> pd.DataFrame:
    """date, symbol, target, fwd_ret and one prediction column per member, for test rows.

    Members see only train-split rows when fitting.
    """
    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]
    if train.empty or test.empty:
        raise ValueError("need both train and test rows")
    if train["date"].max() >= test["date"].min():
        raise ValueError("train rows must all come before the test rows")

    def X(rows):
        return rows[features].set_axis(pd.DatetimeIndex(rows["date"], name="date"), axis=0)

    out = test[["date", "symbol", "target", "fwd_ret"]].reset_index(drop=True)
    for name, factory in factories.items():
        print(f"  fitting {name} on {len(train):,} train rows ...", flush=True)
        model = factory().fit(X(train), train["target"])
        out[name] = np.asarray(model.predict(X(test)), dtype=float)
        print(f"    {model!r}")
    return out


def blend_test(test_preds: pd.DataFrame, members: list[str], weights: np.ndarray) -> pd.DataFrame:
    ranks = rank_within_date(test_preds, members).to_numpy()
    return pd.DataFrame(
        {
            "date": test_preds["date"].to_numpy(),
            "symbol": test_preds["symbol"].to_numpy(),
            "fold": "test",
            "pred": ranks @ weights,
            "target": test_preds["target"].to_numpy(),
            "fwd_ret": test_preds["fwd_ret"].to_numpy(),
        }
    )


def main(argv: list[str] | None = None) -> None:
    from trading.modeling.run import EXPERIMENTS_DIR, load_dataset, parse_settings, report

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--members", default=",".join(MEMBERS))
    ap.add_argument("--method", choices=["mean", "stacked"], default="mean")
    args = ap.parse_args(argv)
    out_dir = EXPERIMENTS_DIR / "_test_run"
    if already_run(out_dir):
        raise SystemExit(
            f"The test set has already been used ({out_dir / MARKER}). It is meant to run once; "
            "delete that folder only if you accept that a rerun is no longer an unbiased test."
        )
    members = args.members.split(",")
    cfg = load_modeling_config()
    _, ev = parse_settings(cfg.raw)
    df = load_dataset()
    features = feature_columns(df)

    if args.method == "stacked":
        val = load_members(members, EXPERIMENTS_DIR)
        weights = stack_weights(rank_within_date(val, members), val["target"])
    else:
        weights = np.full(len(members), 1 / len(members))
    print(f"Test-set run: {args.method} ensemble of {members}, weights {np.round(weights, 3)}")

    test_preds = fit_and_predict_test(df, features, {m: make_model(m) for m in members})
    preds = blend_test(test_preds, members, weights)
    for m in members:
        ic = (
            test_preds.assign(
                r=test_preds.groupby("date")[m].rank(),
                t=test_preds.groupby("date")["target"].rank(),
            )
            .groupby("date")[["r", "t"]]
            .apply(lambda g: g["r"].corr(g["t"]))
            .mean()
        )
        print(f"  member {m}: test IC {ic:+.4f}")
    report(
        preds,
        "_test_run",
        cfg,
        ev,
        cut_before=None,
        out_dir=out_dir,
        count_trial=False,
        extra={
            "model": f"ensemble:{args.method}",
            "members": members,
            "weights": dict(zip(members, map(float, weights), strict=True)),
            "test_start": str(cfg.test_start),
        },
    )
    test_preds.to_parquet(out_dir / "member_predictions.parquet", index=False)


if __name__ == "__main__":
    main()
