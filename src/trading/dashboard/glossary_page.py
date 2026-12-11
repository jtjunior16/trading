"""Glossary: every metric, method term, abbreviation and feature, searchable."""

import streamlit as st

from trading.dashboard import data
from trading.glossary import TERMS, Term

GROUPS = {
    "metric": "Metrics",
    "method": "Method",
    "data": "Data",
    "run": "Run fields",
    "feature": "Features",
}


def matches(term: Term, key: str, query: str) -> bool:
    q = query.lower().strip()
    return not q or any(q in s.lower() for s in (key, term.label, term.short, term.read))


def render() -> None:
    st.title("Glossary")
    st.caption("The same definitions appear when you hover a column header or metric title.")
    query = st.text_input("Search", placeholder="e.g. Sharpe, IC, TTM, book-to-market")
    terms = {**TERMS, **data.all_feature_terms()}
    tabs = st.tabs(list(GROUPS.values()))
    for tab, group in zip(tabs, GROUPS, strict=True):
        with tab:
            shown = 0
            for key, t in sorted(terms.items(), key=lambda kv: kv[1].label.lower()):
                if t.group != group or not matches(t, key, query):
                    continue
                shown += 1
                st.markdown(f"**{t.label}**" + (f"  ·  `{key}`" if key != t.label else ""))
                st.markdown(t.short)
                if t.read:
                    st.markdown(f"*How to read it:* {t.read}")
                if t.formula:
                    st.markdown(f"*Formula:* {t.formula}")
                if t.source:
                    st.caption(f"Computed in `{t.source}`")
                st.divider()
            if not shown:
                st.caption("No matching terms.")
