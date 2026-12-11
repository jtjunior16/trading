"""Compare 2-4 runs: curves, cumulative IC, year by year, and how alike their predictions are."""

import pandas as pd
import streamlit as st

from trading.dashboard import charts, data, ui
from trading.modeling import experiments as ex

METRICS = [
    "run",
    "feature_set",
    "ic_mean",
    "ic_t",
    "cagr",
    "sharpe",
    "max_drawdown",
    "annual_turnover",
    "excess_sharpe",
    "dsr",
]


def render() -> None:
    st.title("Compare runs")
    runs = data.runs()
    if len(runs) < 2:
        st.info("Need at least two runs to compare.")
        return
    lb = ex.leaderboard(runs)
    trials = lb[lb["kind"] == "trial"]["run"].tolist()
    picked = st.multiselect(
        f"Runs (up to {charts.MAX_COMPARE}; colours follow the order you pick)",
        lb["run"].tolist(),
        default=trials[:3],
        max_selections=charts.MAX_COMPARE,
        help=data.tip("run"),
    )
    if len(picked) < 2:
        st.info("Pick at least two runs.")
        return
    by = data.run_by_name()
    kinds = {by[n].kind == "test" for n in picked}
    if len(kinds) > 1:
        st.warning("You picked validation runs and the test-set run: their dates differ.")
    dark = data.is_dark()

    ui.table(lb.set_index("run").loc[picked].reset_index()[METRICS], width="stretch")

    curves = {n: ex.curves(by[n]) for n in picked}
    eq = {n: ex.equity(c)["model"] for n, c in curves.items() if not c.empty}
    ref = next((ex.equity(c)["spy"] for c in curves.values() if not c.empty), None)
    left, right = st.columns(2)
    with left:
        if eq:
            table = pd.DataFrame(eq).resample("ME").last().round(3)
            ui.chart(
                charts.multi_line_chart(
                    eq, "Growth of $1", "Growth of $1", "$.2f", reference=ref, dark=dark
                ),
                table,
                "Monthly values",
            )
    with right:
        cum = {}
        for n in picked:
            w = data.weekly_ic(n)
            w.index = pd.to_datetime(w.index)
            cum[n] = w.cumsum()
        ui.chart(
            charts.multi_line_chart(
                cum, "Cumulative weekly IC", "Sum of weekly IC", ".2f", dark=dark
            ),
            pd.DataFrame(cum).resample("ME").last().round(3),
            "Monthly values",
        )
        st.caption(
            "A steadily rising line means the ranking skill held up; flat or falling "
            "stretches show when it stopped working."
        )

    st.subheader("Year by year")
    yic = ex.yearly_ic([by[n] for n in picked]).pivot(index="year", columns="run", values="ic")
    yret = pd.DataFrame(
        {
            n: (1 + c["model"]).groupby(c.index.year).prod() - 1
            for n, c in curves.items()
            if not c.empty
        }
    )
    left, right = st.columns(2)
    with left:
        st.markdown("**IC by year**", help=data.tip("ic_mean"))
        st.dataframe(yic[picked].style.format("{:+.3f}"), width="stretch")
    with right:
        st.markdown("**Portfolio return by calendar year**", help=data.tip("cagr"))
        if len(yret):
            st.dataframe(yret.style.format("{:.1%}"), width="stretch")

    st.subheader("How alike are their predictions?")
    corr = data.prediction_correlation(picked)
    if len(corr):
        ui.chart(
            charts.heatmap(corr, "Correlation of weekly prediction ranks", ".2f", dark, zmax=1.0),
            corr.round(3),
            "Correlation table",
        )
        st.caption(
            "Low correlation between good models is what makes an ensemble work: "
            "their mistakes partly cancel."
        )
