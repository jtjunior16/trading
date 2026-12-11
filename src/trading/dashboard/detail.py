"""Model detail: one run's metrics, curves, IC over time, deciles and what it fitted."""

import pandas as pd
import streamlit as st

from trading.dashboard import charts, data, ui
from trading.modeling import experiments as ex

ROLLING_WEEKS = 26


def pick_run(key: str = "detail_run") -> ex.Run | None:
    runs = data.runs()
    if not runs:
        st.info("No runs yet.")
        return None
    lb = ex.leaderboard(runs)
    order = list(lb["run"])  # best Sharpe first
    by = data.run_by_name()
    name = st.selectbox(
        "Run",
        order,
        key=key,
        help=data.tip("run"),
        format_func=lambda n: f"{n} ({by[n].kind})" if by[n].kind != "trial" else n,
    )
    return by[name]


def render() -> None:
    st.title("Model detail")
    run = pick_run()
    if run is None:
        return
    s = run.summary
    # From the full leaderboard: an ensemble's feature set comes from its members' runs.
    full = ex.leaderboard(data.runs())
    row = full[full["run"] == run.name].iloc[0]
    st.caption(
        f"Model `{row['model']}` · features: {row['feature_set']} · {row['kind']} · "
        f"portfolio {row['start']} to {row['end']}"
    )
    dark = data.is_dark()

    cols = st.columns(4)
    ui.metric(cols[0], "ic_mean", row["ic_mean"], "{:+.4f}")
    ui.metric(cols[1], "ic_t", row["ic_t"], "{:+.2f}")
    ui.metric(
        cols[2],
        "sharpe",
        row["sharpe"],
        "{:.2f}",
        caption=f"95%: {row['sharpe_low']:.2f} to {row['sharpe_high']:.2f}",
    )
    ui.metric(cols[3], "dsr", row["dsr"], "{:.2f}", caption=f"after {row['trials_at_run']} trials")
    cols = st.columns(4)
    ui.metric(cols[0], "cagr", row["cagr"], "{:.1%}")
    ui.metric(cols[1], "max_drawdown", row["max_drawdown"], "{:.1%}")
    ui.metric(cols[2], "annual_turnover", row["annual_turnover"], "{:.1f}x")
    ui.metric(cols[3], "excess_sharpe", row["excess_sharpe"], "{:+.2f}")

    curves = ex.curves(run)
    if curves.empty:
        st.warning("No saved curves for this run: `python -m trading.modeling.rebuild` adds them.")
    else:
        eq, dd = ex.equity(curves), ex.drawdown(ex.equity(curves))
        left, right = st.columns(2)
        with left:
            ui.chart(
                charts.equity_chart(eq, "Growth of $1: model, top-50 momentum, SPY", dark),
                eq.resample("ME").last().round(3),
                "Monthly values",
            )
        with right:
            ui.chart(
                charts.drawdown_chart(dd, "Drawdown from the running peak", dark),
                dd.resample("ME").min().round(3),
                "Monthly worst drawdown",
            )

    left, right = st.columns(2)
    by_year = pd.Series({int(k): v for k, v in s["ic"].get("ic_by_year", {}).items()}).sort_index()
    with left:
        ui.chart(
            charts.signed_bar_chart(
                by_year, "IC by year (validation)", "Mean weekly IC", dark=dark
            ),
            by_year.rename("IC").to_frame(),
            "IC by year",
        )
    with right:
        weekly = data.weekly_ic(run.name)
        rolling = weekly.rolling(ROLLING_WEEKS, min_periods=ROLLING_WEEKS // 2).mean().dropna()
        rolling.index = pd.to_datetime(rolling.index)
        ui.chart(
            charts.multi_line_chart(
                {"Rolling IC": rolling},
                f"IC, {ROLLING_WEEKS}-week rolling average",
                "IC",
                ".3f",
                dark=dark,
            ),
            rolling.resample("ME").last().round(4).rename("rolling IC").to_frame(),
            "Monthly values",
        )
    st.caption(data.tip("ic_mean"))

    dec = pd.Series({int(k): v for k, v in s.get("deciles", {}).items()}).sort_index()
    if len(dec):
        ui.chart(
            charts.decile_chart(dec, "Mean 4-week return by prediction decile", dark),
            dec.rename("mean 4-week return").to_frame(),
            "Deciles",
        )
        st.caption(data.tip("spread"))

    fitted = ex.fitted(run)
    if fitted:
        with st.expander("What each fold fitted"):
            st.dataframe(
                pd.DataFrame(
                    {"validation year": list(fitted), "fitted model": list(fitted.values())}
                ),
                hide_index=True,
                width="stretch",
            )
    imp = ex.importance(run)
    if imp:
        st.subheader("Feature importance (last fold)")
        st.caption("Hover a feature for its definition.")
        cols = st.columns(len(imp))
        for col, (measure, values) in zip(cols, imp.items(), strict=True):
            top = values.sort_values(ascending=False).head(12)
            table = pd.DataFrame({"feature": top.index, measure: top.values})
            with col:
                st.markdown(f"**{measure.replace('_', ' ')}**")
                st.dataframe(
                    table.assign(definition=[data.tip(f).split("\n")[0] for f in table["feature"]]),
                    hide_index=True,
                    width="stretch",
                )
