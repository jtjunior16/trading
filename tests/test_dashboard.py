"""Dashboard: every page renders, charts carry the right series, every column has hover help."""

import json

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from test_experiments import make_run

from trading.dashboard import charts
from trading.dashboard.compare import METRICS
from trading.dashboard.leaderboard import SHOWN
from trading.glossary import help_text

PAGES = ["leaderboard", "detail", "compare", "features", "integrity", "glossary_page"]


@pytest.fixture
def experiments(tmp_path, monkeypatch):
    make_run(tmp_path, "ols", model="ols", n_trials=1)
    make_run(
        tmp_path,
        "mlp_fund",
        model="mlp",
        sharpe=0.9,
        n_trials=2,
        features="all",
        fitted={"2019": "mlp(...)"},
        importance={"model_importance": {"mom_4": 0.3}},
    )
    make_run(
        tmp_path, "_test_run", file="result.json", model="ensemble:mean", test_start="2025-01-01"
    )
    screen = tmp_path / "_screen"
    screen.mkdir()
    (screen / "screen.json").write_text(
        json.dumps(
            {
                "summary": {
                    "mom_4": {
                        "ic_mean": -0.025,
                        "ic_t": -2.1,
                        "hit_rate": 0.45,
                        "weeks": 400,
                        "2019": -0.07,
                        "2020": 0.01,
                    },
                    "roe": {
                        "ic_mean": 0.012,
                        "ic_t": 1.1,
                        "hit_rate": 0.55,
                        "weeks": 400,
                        "2019": 0.02,
                        "2020": 0.01,
                    },
                },
                "decay": {"mom_4": {"1w": -0.02, "4w": -0.025}, "roe": {"1w": 0.01, "4w": 0.012}},
                "clusters": [{"leader": "mom_4", "members": ["ma_gap_10"]}],
                "vif": {"mom_4": 1.2},
            }
        )
    )
    pd.DataFrame(
        [[1.0, 0.1], [0.1, 1.0]], index=["mom_4", "roe"], columns=["mom_4", "roe"]
    ).to_parquet(screen / "rank_correlation.parquet")
    monkeypatch.setenv("TRADING_EXPERIMENTS_DIR", str(tmp_path))
    return tmp_path


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders(experiments, page):
    at = AppTest.from_string(f"from trading.dashboard import {page}\n{page}.render()")
    at.run(timeout=60)
    assert not at.exception, at.exception


def test_pages_render_with_no_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("TRADING_EXPERIMENTS_DIR", str(tmp_path))
    for page in PAGES:
        at = AppTest.from_string(f"from trading.dashboard import {page}\n{page}.render()")
        at.run(timeout=60)
        assert not at.exception, (page, at.exception)


def test_leaderboard_shows_trials_and_hurdle_with_help(experiments):
    at = AppTest.from_string("from trading.dashboard import leaderboard\nleaderboard.render()")
    at.run(timeout=60)
    tiles = {m.label: m for m in at.metric}
    assert tiles["Trials"].value == "2"
    assert tiles["Trials"].help and tiles["Luck hurdle"].help
    assert len(at.dataframe) == 2  # benchmarks and runs


def test_every_shown_column_has_hover_help():
    for col in [*SHOWN, *METRICS, "feature", "group"]:
        if col in ("feature", "group"):
            continue  # labels, not terms; features themselves are defined per row
        assert help_text(col), col


def test_whole_app_starts_on_the_leaderboard(experiments):
    at = AppTest.from_file("../app/dashboard.py")
    at.run(timeout=60)
    assert not at.exception
    assert at.title[0].value == "Leaderboard"


def test_equity_chart_roles_and_colors():
    idx = pd.bdate_range("2020-01-01", periods=5)
    eq = pd.DataFrame({"model": 1.0, "spy": 1.0, "momentum_top50": 1.0}, index=idx)
    fig = charts.equity_chart(eq, "t")
    names = [t.name for t in fig.data]
    assert names == ["Model", "Top-50 momentum", "SPY"]
    assert fig.data[0].line.color == charts.LIGHT["series"][0]
    assert fig.data[2].line.color == charts.LIGHT["reference"]
    dark = charts.equity_chart(eq, "t", dark=True)
    assert dark.data[0].line.color == charts.DARK["series"][0]


def test_multi_line_chart_keeps_slot_order_and_caps_at_four():
    s = pd.Series([1.0, 2.0], index=pd.bdate_range("2020-01-01", periods=2))
    fig = charts.multi_line_chart({"a": s, "b": s}, "t", "y", reference=s)
    assert [t.line.color for t in fig.data] == [
        *charts.LIGHT["series"][:2],
        charts.LIGHT["reference"],
    ]
    with pytest.raises(ValueError, match="at most 4"):
        charts.multi_line_chart({k: s for k in "abcde"}, "t", "y")


def test_signed_bars_and_diverging_heatmap():
    bars = charts.signed_bar_chart(pd.Series({2019: 0.02, 2020: -0.01}), "t", "IC")
    assert list(bars.data[0].marker.color) == [charts.LIGHT["positive"], charts.LIGHT["negative"]]
    heat = charts.heatmap(pd.DataFrame([[0.5, -0.2]], index=["x"], columns=["a", "b"]), "t")
    assert heat.data[0].zmid == 0 and heat.data[0].zmin == -heat.data[0].zmax
    empty = charts.heatmap(pd.DataFrame([[np.nan]]), "t")
    assert empty.data[0].zmax == 1.0


def _luminance(hex_color: str) -> float:
    rgb = [int(hex_color.lstrip("#")[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast(a: str, b: str) -> float:
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


@pytest.mark.parametrize("dark", [False, True])
def test_hover_popups_match_the_theme_and_are_readable(dark):
    idx = pd.bdate_range("2020-01-01", periods=5)
    fig = charts.equity_chart(pd.DataFrame({"model": 1.0, "spy": 1.0}, index=idx), "t", dark)
    hl = fig.layout.hoverlabel
    p = charts.palette(dark)
    assert hl.bgcolor == p["hover_bg"] and hl.font.color == p["hover_text"]
    assert contrast(hl.bgcolor, hl.font.color) >= 4.5
    if dark:  # a dark pop-up on the dark theme, not Plotly's white default
        assert _luminance(hl.bgcolor) < 0.05


def test_axes_have_room_and_time_charts_show_dates():
    idx = pd.bdate_range("2019-01-01", "2024-12-31")
    fig = charts.equity_chart(pd.DataFrame({"model": 1.0, "spy": 1.0}, index=idx), "t")
    m = fig.layout.margin
    assert m.l >= 50 and m.b >= 40  # tick labels and axis titles aren't clipped
    assert fig.layout.yaxis.automargin and fig.layout.xaxis.automargin
    assert fig.layout.yaxis.title.standoff >= 8  # title clear of the numbers
    x = fig.layout.xaxis
    assert x.type == "date" and x.tickformat == "%Y" and x.showticklabels
    s = pd.Series(range(len(idx)), index=idx, dtype=float)
    assert charts.multi_line_chart({"a": s}, "t", "y").layout.xaxis.type == "date"
    bars = charts.signed_bar_chart(pd.Series({2019: 0.1}), "t", "IC")
    assert bars.layout.xaxis.type != "date"  # year categories stay categories


def test_missing_values_show_as_a_dash_not_none():
    from trading.dashboard.ui import styled

    df = pd.DataFrame(
        {
            "run": ["SPY (buy and hold)", "ols"],
            "ic_mean": [np.nan, 0.0133],
            "years_positive": [None, "3/6"],
            "max_drawdown": [-0.338, -0.3812],
        }
    )
    html = styled(df).to_html()
    assert "None" not in html and "nan" not in html
    assert html.count("—") == 2
    assert "-33.8%" in html and "-38.1%" in html and "+0.0133" in html


def test_detail_shows_an_ensembles_feature_set_from_its_members(tmp_path, monkeypatch):
    make_run(tmp_path, "mlp_fund", model="mlp", n_trials=1, features="all")
    make_run(tmp_path, "ens", model="ensemble:mean", sharpe=2.0, n_trials=2, members=["mlp_fund"])
    monkeypatch.setenv("TRADING_EXPERIMENTS_DIR", str(tmp_path))
    at = AppTest.from_string("from trading.dashboard import detail\ndetail.render()")
    at.run(timeout=60)
    assert at.selectbox[0].value == "ens"  # best Sharpe first
    assert "features: all" in at.caption[0].value


def test_leaderboard_tables_have_no_empty_cells(experiments):
    """Streamlit prints empty cells as "None", so neither table may have any."""
    at = AppTest.from_string("from trading.dashboard import leaderboard\nleaderboard.render()")
    at.run(timeout=60)
    assert len(at.dataframe) == 2  # benchmarks, then runs
    bench, runs = (d.value for d in at.dataframe)
    assert list(bench["run"]) == ["SPY (buy and hold)", "Top-50 momentum"]
    assert not bench.isna().any().any() and not runs.isna().any().any()
    for opt in at.radio[0].options:
        at.radio[0].set_value(opt).run(timeout=60)
        assert not at.exception
        for d in at.dataframe:
            assert not d.value.isna().any().any(), opt
