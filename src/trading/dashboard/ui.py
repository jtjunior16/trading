"""Shared Streamlit pieces: self-explaining table headers, metric tiles, data expanders."""

import pandas as pd
import streamlit as st

from trading.dashboard.data import label, tip

PERCENT = {"cagr", "volatility", "max_drawdown", "spread", "ic_hit_rate", "return"}
TWO_DP = {"sharpe", "sharpe_low", "sharpe_high", "excess_sharpe", "dsr", "ic_t", "hurdle_sharpe"}
FOUR_DP = {"ic_mean"}


def column_config(columns, extra_help: dict[str, str] | None = None) -> dict:
    """Header label, hover definition and number format for every known column."""
    cfg = {}
    for c in columns:
        h = (extra_help or {}).get(c) or tip(c)
        name = label(c)
        if c in PERCENT:
            cfg[c] = st.column_config.NumberColumn(name, help=h, format="percent")
        elif c in TWO_DP:
            cfg[c] = st.column_config.NumberColumn(name, help=h, format="%.2f")
        elif c in FOUR_DP:
            cfg[c] = st.column_config.NumberColumn(name, help=h, format="%+.4f")
        elif c == "annual_turnover":
            cfg[c] = st.column_config.NumberColumn(name, help=h, format="%.1fx")
        elif c == "trials_at_run":
            cfg[c] = st.column_config.NumberColumn(name, help=h, format="%d")
        else:
            cfg[c] = st.column_config.Column(name, help=h or None)
    return cfg


def table(df: pd.DataFrame, extra_help: dict[str, str] | None = None, **kw) -> None:
    st.dataframe(df, column_config=column_config(df.columns, extra_help), hide_index=True, **kw)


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
