"""Time-series and cross-sectional transforms."""

import numpy as np
import pandas as pd
import pytest

from trading.modeling.transforms import (
    apply_transforms,
    normalize,
    parse_transform,
    rank,
    winsorize,
    zscore,
)


def test_log_and_sqrt_turn_invalid_values_into_nan():
    x = pd.Series([-1.0, 0.0, 4.0])
    assert apply_transforms(x, ["log"]).isna().tolist() == [True, True, False]
    assert apply_transforms(x, ["sqrt"]).tolist()[1:] == [0.0, 2.0]
    assert np.isnan(apply_transforms(x, ["sqrt"]).iloc[0])
    assert apply_transforms(pd.Series([-1.0, 0.5]), ["log1p"]).isna().tolist() == [True, False]


def test_windowed_transforms_look_back_only():
    x = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    assert apply_transforms(x, ["mean_2"]).tolist()[1:] == [1.5, 2.5, 3.5, 4.5]
    assert apply_transforms(x, ["diff_2"]).tolist()[2:] == [2.0, 2.0, 2.0]
    assert apply_transforms(x, ["lag_1"]).tolist()[1:] == [1.0, 2.0, 3.0, 4.0]
    assert apply_transforms(x, ["pct_1"]).iloc[1] == pytest.approx(1.0)
    assert apply_transforms(x, ["mean_2"]).isna().iloc[0]


def test_transforms_apply_in_order():
    x = pd.Series([1.0, np.e, np.e**2])
    assert apply_transforms(x, ["log", "diff_1"]).tolist()[1:] == pytest.approx([1.0, 1.0])


@pytest.mark.parametrize("bad", ["exp", "mean_0", "mean_", "mean4", "lag_x"])
def test_unknown_transform_raises(bad):
    with pytest.raises(ValueError, match="unknown transform"):
        parse_transform(bad)


def test_winsorize_clips_each_row_to_its_quantiles():
    x = pd.DataFrame([[1.0, 2.0, 3.0, 100.0], [-50.0, 0.0, 1.0, 2.0]])
    w = winsorize(x, 0.0, 0.75)
    assert w.iloc[0, 3] == pytest.approx(np.quantile([1, 2, 3, 100], 0.75))
    assert w.iloc[1, 0] == -50.0  # lower bound 0th percentile keeps the minimum


def test_zscore_and_rank_are_per_row():
    x = pd.DataFrame([[1.0, 2.0, 3.0], [10.0, 10.0, 10.0]])
    z = zscore(x)
    assert z.iloc[0].tolist() == pytest.approx([-1.0, 0.0, 1.0])
    assert z.iloc[1].isna().all()  # no spread
    r = rank(pd.DataFrame([[5.0, 1.0, 3.0, 2.0]]))
    assert r.iloc[0].tolist() == pytest.approx([0.5, -0.25, 0.25, 0.0])


def test_normalize_only_sees_masked_stocks():
    x = pd.DataFrame([[1.0, 2.0, 3.0, 1000.0]], columns=list("ABCD"))
    mask = pd.DataFrame([[True, True, True, False]], columns=list("ABCD"))
    out = normalize(x, mask, "zscore", clip=None)
    assert np.isnan(out.loc[0, "D"])
    assert out.loc[0, ["A", "B", "C"]].tolist() == pytest.approx([-1.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="normalize method"):
        normalize(x, mask, "minmax")
