"""Leaderboard: every run, sortable, with SPY and momentum as reference rows."""

import streamlit as st

from trading.dashboard import data, ui
from trading.modeling import experiments as ex

SHOWN = [
    "run",
    "family",
    "feature_set",
    "ic_mean",
    "ic_t",
    "ic_hit_rate",
    "years_positive",
    "spread",
    "cagr",
    "volatility",
    "sharpe",
    "sharpe_low",
    "sharpe_high",
    "max_drawdown",
    "annual_turnover",
    "excess_sharpe",
    "dsr",
    "trials_at_run",
]
BENCHMARK_COLUMNS = ["run", "cagr", "volatility", "sharpe", "max_drawdown", "annual_turnover"]
KINDS = {
    "Validation trials (2019-2024)": "trial",
    "Reproduction checks": "check",
    "Test-set run (2025-26, run once)": "test",
}


def render() -> None:
    st.title("Leaderboard")
    runs = data.runs()
    if not runs:
        st.info("No runs yet. Score a model with `python -m trading.modeling.run --model ols`.")
        return
    state = ex.trial_state(runs)
    c1, c2, c3, c4 = st.columns(4)
    ui.metric(c1, "trials", state["trials"], "{:d}")
    ui.metric(c2, "hurdle_sharpe", state["hurdle_sharpe"])
    c3.metric(
        "Test set",
        "spent" if state["test_used"] else "sealed",
        help=data.tip("test_set"),
    )
    c4.metric(
        "Validation window", f"{state['validation_days']:,} days", help=data.tip("validation")
    )
    st.caption(
        "Hover a column header for its definition. Click a header to sort. "
        "The Glossary page lists every term."
    )

    lb = ex.leaderboard(runs)
    f1, f2, f3 = st.columns([2, 2, 3])
    kind_label = f3.radio("Runs", list(KINDS), horizontal=True, help=data.tip("kind"))
    kind = KINDS[kind_label]
    pool = lb[lb["kind"] == kind]
    families = f1.multiselect(
        "Model family", sorted(pool["family"].unique()), help=data.tip("family")
    )
    sets = f2.multiselect(
        "Feature set", sorted(pool["feature_set"].unique()), help=data.tip("feature_set")
    )
    if families:
        pool = pool[pool["family"].isin(families)]
    if sets:
        pool = pool[pool["feature_set"].isin(sets)]

    shown = pool[SHOWN]
    refs = ex.references(runs, kind)
    if len(refs):
        # Benchmarks get their own table with only the columns they have: Streamlit prints an
        # empty cell as "None", whatever formatting the table carries.
        window = f"{refs['start'].iloc[0]} to {refs['end'].iloc[0]}"
        st.markdown(f"**Benchmarks** · same dates as the runs below ({window})")
        ui.table(refs[BENCHMARK_COLUMNS], width="stretch")
    st.markdown(f"**{kind_label}** · {len(pool)} runs")
    ui.table(shown, width="stretch", height=min(38 * (len(shown) + 1) + 4, 760))
    if kind == "trial":
        st.caption(
            f"A run's Sharpe needs to clear the luck hurdle ({state['hurdle_sharpe']:.2f} after "
            f"{state['trials']} trials) to stand out; its deflated Sharpe already accounts for "
            "the trials run before it."
        )
