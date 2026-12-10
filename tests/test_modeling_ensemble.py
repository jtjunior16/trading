"""Ensemble blending and the one-time test-set run."""

import numpy as np
import pandas as pd
import pytest

from trading.modeling.ensemble import blend, choose_method, rank_within_date, stack_weights
from trading.modeling.final_test import already_run, blend_test, fit_and_predict_test
from trading.modeling.models import FeatureModel


def members_frame(n_weeks=160, n=40, seed=0):
    """Member 'good' tracks the target, 'bad' is noise, 'flip' is anti-correlated."""
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2019-01-04", periods=n_weeks, freq="W-FRI")
    rows = []
    for w in weeks:
        t = rng.normal(size=n)
        rows += [
            (w, f"S{i}", t[i], t[i] + rng.normal(), rng.normal(), -t[i] + rng.normal())
            for i in range(n)
        ]
    df = pd.DataFrame(rows, columns=["date", "symbol", "fwd_ret", "good", "bad", "flip"])
    df["target"] = df.groupby("date")["fwd_ret"].rank(pct=True) - 0.5
    return df


def test_mean_blend_is_the_average_of_weekly_ranks():
    df = members_frame(n_weeks=5)
    out, weights = blend(df, ["good", "bad"], "mean")
    ranks = rank_within_date(df, ["good", "bad"])
    assert out["pred"].to_numpy() == pytest.approx(ranks.mean(axis=1).to_numpy())
    assert all(w == {"good": 0.5, "bad": 0.5} for w in weights.values())
    assert list(out.columns) == ["date", "symbol", "fold", "pred", "target", "fwd_ret"]


def test_stack_weights_are_non_negative_and_sum_to_one():
    df = members_frame()
    w = stack_weights(rank_within_date(df, ["good", "bad", "flip"]), df["target"])
    assert w.sum() == pytest.approx(1.0) and (w >= 0).all()
    assert w[0] > 0.8 and w[2] == 0.0  # the anti-correlated member gets nothing


def test_stacking_uses_only_earlier_years():
    df = members_frame()
    _, w = blend(df, ["good", "bad"], "stacked")
    first = min(w)
    assert w[first] == {"good": 0.5, "bad": 0.5}  # no history yet
    # Scrambling the last year's targets must not change any earlier year's weights.
    last = max(w)
    df2 = df.copy()
    in_last = pd.DatetimeIndex(df2["date"]).year == last
    df2.loc[in_last, "target"] = np.random.default_rng(9).permutation(df2.loc[in_last, "target"])
    _, w2 = blend(df2, ["good", "bad"], "stacked")
    assert all(w[y] == w2[y] for y in w if y <= last)
    with pytest.raises(ValueError, match="method"):
        blend(df, ["good"], "median")


def test_choose_method_needs_a_clear_win_for_stacking():
    def s(ic, sharpe):
        return {"ic": {"ic_mean": ic}, "bootstrap_sharpe": {"sharpe": sharpe}}

    assert choose_method(s(0.020, 0.7), s(0.024, 0.8)) == "mean"  # gain 0.004 < 0.005
    assert choose_method(s(0.020, 0.7), s(0.030, 0.6)) == "mean"  # lower Sharpe
    assert choose_method(s(0.020, 0.7), s(0.030, 0.8)) == "stacked"


def test_test_run_fits_on_train_rows_only(tmp_path):
    df = members_frame(n_weeks=60)
    df["split"] = np.where(df["date"] < df["date"].unique()[40], "train", "test")
    df["target_end"] = df["date"] + pd.Timedelta(weeks=4)

    class Spy(FeatureModel):
        seen = []

        def fit(self, X, y):
            Spy.seen.append(X.index.max())
            return super().fit(X, y)

    out = fit_and_predict_test(df, ["good"], {"good": lambda: Spy("good")})
    assert Spy.seen[0] < df.loc[df.split == "test", "date"].min()
    assert len(out) == (df.split == "test").sum()
    blended = blend_test(out, ["good"], np.array([1.0]))
    assert blended["fold"].eq("test").all()

    bad = df.copy()
    bad.loc[bad.index[-1], "split"] = "train"  # a train row after the test rows start
    with pytest.raises(ValueError, match="before the test rows"):
        fit_and_predict_test(bad, ["good"], {"good": lambda: FeatureModel("good")})


def test_run_once_guard(tmp_path):
    assert not already_run(tmp_path)
    (tmp_path / "result.json").write_text("{}")
    assert already_run(tmp_path)
