"""Model-comparison dashboard. Run: uv run streamlit run app/dashboard.py

Reads the saved runs in data/processed/experiments/ (local only, nothing is
published). Every column header and metric title shows its definition on
hover; the Glossary page lists them all.
"""

import streamlit as st

from trading.dashboard import compare, detail, features, glossary_page, integrity, leaderboard

st.set_page_config(page_title="Model comparison", layout="wide")

pages = [
    st.Page(leaderboard.render, title="Leaderboard", url_path="leaderboard", default=True),
    st.Page(detail.render, title="Model detail", url_path="detail"),
    st.Page(compare.render, title="Compare", url_path="compare"),
    st.Page(features.render, title="Features", url_path="features"),
    st.Page(integrity.render, title="Integrity", url_path="integrity"),
    st.Page(glossary_page.render, title="Glossary", url_path="glossary"),
]
st.navigation(pages).run()
