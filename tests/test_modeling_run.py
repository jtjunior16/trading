"""Feature-set selection for model runs."""

import pytest

from trading.modeling.features import expand_specs
from trading.modeling.run import select_features

SPECS = expand_specs(
    {
        "mom_4": {"fn": "momentum", "params": {"lookback": 4}},
        "mom_4_sn": {"fn": "momentum", "params": {"lookback": 4}, "neutral": "sector"},
        "spy_trend": {"fn": "market_trend"},
        "bm": {"fn": "book_to_market"},
        "bm_sn": {"fn": "book_to_market", "neutral": "sector"},
    }
)
COLS = ["mom_4", "mom_4_sn", "spy_trend", "bm", "bm_sn"]


def test_feature_sets_by_group():
    assert select_features(COLS, SPECS, "all") == COLS
    # price: price and market features, without sector-neutral ones (they need SEC sectors)
    assert select_features(COLS, SPECS, "price") == ["mom_4", "spy_trend"]
    assert select_features(COLS, SPECS, "fundamental") == ["bm", "bm_sn"]


def test_unknown_columns_raise():
    with pytest.raises(ValueError, match="not in the feature config"):
        select_features([*COLS, "mystery"], SPECS, "price")
