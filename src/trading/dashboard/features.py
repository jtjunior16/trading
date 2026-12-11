"""Features: the screen's IC table and heatmap, decay, correlations and clusters."""

import pandas as pd
import streamlit as st

from trading.dashboard import charts, data, ui
from trading.modeling import experiments as ex
from trading.modeling.features import FEATURES

GROUP_LABELS = {
    "price": "Price & volume",
    "fundamental": "Fundamentals (SEC)",
    "sector": "Sector-neutral",
    "market": "Market-wide",
}


def feature_groups() -> dict[str, str]:
    """feature name -> group label, from the dataset's feature config."""
    try:
        from trading.modeling.dataset import load_modeling_config

        specs = load_modeling_config().features
    except Exception:  # noqa: BLE001
        return {}
    return {s.name: GROUP_LABELS["sector" if s.neutral else FEATURES[s.fn].group] for s in specs}


def render() -> None:
    st.title("Features")
    sc = ex.screen(data.experiments_dir())
    if not sc.get("summary"):
        st.info("No screen saved yet: run `uv run python -m trading.modeling.screen`.")
        return
    st.caption(
        "From the feature screen on training rows (2016-2024). Hover a feature name for its "
        "definition. Market-wide features have no cross-sectional IC and aren't screened."
    )
    dark = data.is_dark()
    groups = feature_groups()
    summary = pd.DataFrame(sc["summary"]).T
    summary.index.name = "feature"
    summary["group"] = [groups.get(f, "Other") for f in summary.index]
    chosen = st.multiselect(
        "Groups",
        sorted(set(summary["group"])),
        help=(
            "Price & volume: from daily prices. Fundamentals: from SEC filings, used the day after "
            "filing. Sector-neutral: ranked within each industry."
        ),
    )
    if chosen:
        summary = summary[summary["group"].isin(chosen)]
    summary = summary.reindex(summary["ic_t"].abs().sort_values(ascending=False).index)

    table = summary.reset_index()[["feature", "group", "ic_mean", "ic_t", "hit_rate"]]
    table = table.rename(columns={"hit_rate": "ic_hit_rate"})
    table["definition"] = [data.tip(f).split("\n")[0] for f in table["feature"]]
    ui.table(table, width="stretch", height=min(36 * (len(table) + 1) + 4, 600))

    years = [c for c in summary.columns if str(c).isdigit()]
    if years:
        heat = summary[years].astype(float)
        ui.chart(
            charts.heatmap(heat, "IC by feature and year (blue = predicted well)", ".3f", dark),
            heat.round(4),
            "IC by year table",
        )

    left, right = st.columns(2)
    with left:
        dec = pd.DataFrame(sc.get("decay", {})).T
        dec = dec.reindex([f for f in summary.index if f in dec.index])
        if len(dec):
            ui.chart(
                charts.heatmap(
                    dec.astype(float), "IC decay: against 1-, 4- and 12-week returns", ".3f", dark
                ),
                dec.round(4),
                "Decay table",
            )
            st.caption("A signal whose IC holds at 12 weeks can be traded slowly and cheaply.")
    with right:
        corr = sc.get("rank_correlation")
        if corr is not None:
            keep = [f for f in summary.index if f in corr.index]
            c = corr.loc[keep, keep]
            ui.chart(
                charts.heatmap(c, "Correlation between features", ".2f", dark, zmax=1.0),
                c.round(3),
                "Correlation table",
            )

    clusters = sc.get("clusters", [])
    if clusters:
        with st.expander("Clusters (|correlation| ≥ 0.7): the strongest feature leads"):
            st.dataframe(
                pd.DataFrame(
                    [{"leader": c["leader"], "members": ", ".join(c["members"])} for c in clusters]
                ),
                hide_index=True,
                width="stretch",
            )
