"""Model-comparison dashboard (Streamlit). Run: uv run streamlit run app/dashboard.py

Pages live in this package, one module per view, each with a `render()`
function; `charts` builds the Plotly figures (no Streamlit, so it's testable)
and `data` wraps the experiment store (trading.modeling.experiments) with
caching. Every term shown has a definition from trading.glossary.
"""
