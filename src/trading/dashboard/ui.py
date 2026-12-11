"""Shared Streamlit pieces: self-explaining table headers, metric tiles, data expanders."""

import pandas as pd
import streamlit as st

from trading.dashboard.data import label, tip

MISSING = "—"
ONE_DP_PERCENT = {"cagr", "volatility", "max_drawdown", "ic_hit_rate", "return"}
TWO_DP_PERCENT = {"spread"}
TWO_DP = {"sharpe", "sharpe_low", "sharpe_high", "excess_sharpe", "dsr", "ic_t", "hurdle_sharpe"}
FOUR_DP = {"ic_mean"}


def formats(columns) -> dict[str, str]:
    """Display format per known column (unknown columns are shown as they are)."""
    out = {}
    for c in columns:
        if c in ONE_DP_PERCENT:
            out[c] = "{:.1%}"
        elif c in TWO_DP_PERCENT:
            out[c] = "{:.2%}"
        elif c in TWO_DP:
            out[c] = "{:.2f}"
        elif c in FOUR_DP:
            out[c] = "{:+.4f}"
        elif c == "annual_turnover":
            out[c] = "{:.1f}x"
        elif c == "trials_at_run":
            out[c] = "{:.0f}"
    return out


def styled(df: pd.DataFrame):
    """The table with number formats applied and missing values shown as a dash."""
    return df.style.format(formats(df.columns), na_rep=MISSING).format(
        na_rep=MISSING, subset=[c for c in df.columns if c not in formats(df.columns)]
    )


def column_config(columns, extra_help: dict[str, str] | None = None) -> dict:
    """Header label and hover definition for every column."""
    return {
        c: st.column_config.Column(label(c), help=((extra_help or {}).get(c) or tip(c)) or None)
        for c in columns
    }


def table(df: pd.DataFrame, extra_help: dict[str, str] | None = None, **kw) -> None:
    st.dataframe(
        styled(df), column_config=column_config(df.columns, extra_help), hide_index=True, **kw
    )


def metric(col, key: str, value, fmt: str = "{:.2f}", caption: str | None = None) -> None:
    """A tile whose title shows its glossary definition on hover."""
    shown = (
        "—" if value is None or (isinstance(value, float) and pd.isna(value)) else fmt.format(value)
    )
    col.metric(label(key), shown, help=tip(key))
    if caption:
        col.caption(caption)


def chart(fig, data: pd.DataFrame | None = None, data_label: str = "Data") -> None:
    """A chart plus a collapsed table of its numbers, so no value is hover-only."""
    st.plotly_chart(fig, width="stretch", theme=None)
    if data is not None:
        with st.expander(data_label):
            st.dataframe(data, width="stretch")
