"""Every term the dashboard shows has a definition."""

from trading.glossary import TERMS, define, feature_terms, help_text
from trading.modeling.dataset import load_modeling_config
from trading.modeling.experiments import LEADERBOARD_COLUMNS


def test_every_leaderboard_column_is_defined():
    missing = [c for c in LEADERBOARD_COLUMNS if c not in TERMS]
    assert missing == []


def test_every_configured_feature_is_defined():
    specs = load_modeling_config().features
    terms = feature_terms(specs)
    assert set(terms) == {s.name for s in specs}
    for name, t in terms.items():
        assert t.short and "`" not in t.short, name  # parameters substituted
        assert t.group == "feature"


def test_feature_definitions_read_naturally():
    terms = feature_terms(load_modeling_config().features)
    assert terms["vol_12"].short.startswith(
        "Annualised standard deviation of daily returns over the last 12 weeks."
    )
    assert terms["mom_1"].short.startswith("Return over the last 1 week ")
    assert "classic 12-1 month momentum" in terms["mom_12_1"].short
    assert "12-1" not in terms["mom_4"].short
    assert terms["ma_gap_10"].short.startswith("Close / its moving average over the last 10 weeks")
    assert not any("weeks-week" in t.short for t in terms.values())
    assert "Sector-neutral" in terms["book_to_market_sn"].short
    assert "SEC filings" in terms["roe"].source


def test_help_text_and_lookup():
    assert "correlation" in help_text("ic_mean") and "0.02-0.05" in help_text("ic_mean")
    assert help_text("no_such_term") == ""
    assert define("sharpe").label == "Sharpe"
    for key, t in TERMS.items():
        assert t.label and t.short, key
