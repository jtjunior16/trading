"""Integrity: how many tries, the luck hurdle, the test set, and the decisions fixed in advance."""

import math

import pandas as pd
import streamlit as st

from trading.dashboard import charts, data, ui
from trading.modeling import experiments as ex
from trading.modeling.stats import TRADING_DAYS, expected_max_sharpe


def hurdle_curve(n_max: int, days: int) -> pd.Series:
    return pd.Series(
        {
            n: expected_max_sharpe(n, 1 / max(days - 1, 1)) * math.sqrt(TRADING_DAYS)
            for n in range(1, n_max + 1)
        }
    )


def render() -> None:
    st.title("Integrity")
    st.caption(
        "Guards against fooling ourselves: every scored run counts as a trial, the best of many "
        "trials looks good by luck, and the test set could be used only once."
    )
    runs = data.runs()
    state = ex.trial_state(runs)
    c1, c2, c3 = st.columns(3)
    ui.metric(c1, "trials", state["trials"], "{:d}")
    ui.metric(c2, "hurdle_sharpe", state["hurdle_sharpe"])
    c3.metric("Test set", "spent" if state["test_used"] else "sealed", help=data.tip("test_set"))
    if state["test_run_at"]:
        c3.caption(f"Used once on {state['test_run_at'][:10]}")

    lb = ex.leaderboard(runs)
    trials = lb[lb["kind"] == "trial"].sort_values("trials_at_run")
    if len(trials):
        pts = trials.rename(columns={"trials_at_run": "trial"})[["trial", "run", "sharpe"]]
        hurdle = hurdle_curve(int(pts["trial"].max()), state["validation_days"])
        ui.chart(
            charts.trials_chart(
                pts, hurdle, "Each trial's Sharpe against the luck hurdle", data.is_dark()
            ),
            pts.assign(hurdle=pts["trial"].map(hurdle)).round(3),
            "Trials table",
        )
        st.caption(data.tip("hurdle_sharpe"))

    test = next((r for r in runs if r.kind == "test"), None)
    if test:
        st.subheader("The one test-set run")
        bt = test.summary["backtest"]
        rows = []
        for key, name in (
            ("model", "Ensemble"),
            ("spy", "SPY"),
            ("momentum_top50", "Top-50 momentum"),
        ):
            if key in bt:
                b = bt[key]
                rows.append(
                    {
                        "run": name,
                        "cagr": float(b["cagr"]),
                        "sharpe": float(b["sharpe"]),
                        "max_drawdown": float(b["max_drawdown"]),
                        "annual_turnover": float(b["annual_turnover"]),
                    }
                )
        st.caption(
            f"{bt['model']['start']} to {bt['model']['end']} · IC "
            f"{test.summary['ic']['ic_mean']:+.4f} (t {test.summary['ic']['ic_t']:+.2f})"
        )
        ui.table(pd.DataFrame(rows), width="stretch")

    st.subheader("Decisions")
    st.caption(
        "From docs/decisions.md, newest first. Pre-registered choices were written down "
        "before the results they govern."
    )
    query = st.text_input("Filter decisions", placeholder="e.g. pre-registered, test set, EDGAR")
    for d in data.decisions():
        text = f"{d['title']} {d['body']}".lower()
        if query and query.lower() not in text:
            continue
        marker = " · pre-registered" if "pre-register" in text or "fixed before" in text else ""
        with st.expander(f"{d['date']} · {d['title']}{marker}"):
            st.markdown(d["body"])
