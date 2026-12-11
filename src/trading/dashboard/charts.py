"""Plotly figures for the dashboard. Pure functions: data in, figure out.

Colour follows a fixed role, the same in every view:
- the model (or the first run picked): blue; momentum: orange; SPY: grey, as
  the reference line. Comparing runs uses the categorical slots in a fixed
  order (blue, orange, aqua, yellow), at most four.
- signed values (IC, correlations) use a diverging blue (positive) / red
  (negative) scale with a grey midpoint at zero.

Palette: the data-viz skill's validated reference instance (light and dark
steps). Marks are thin (2px lines), gridlines quiet and solid, every chart has
hover values, and a legend whenever it has two or more series.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

LIGHT = {
    "series": ["#257de0", "#f47230", "#00b894", "#f2a600"],
    "reference": "#8a8a8a",
    "positive": "#257de0",
    "negative": "#ec4647",
    "neutral": "#efefef",
    "grid": "#e6e6e6",
    "text": "#191919",
    "muted": "#666666",
    "hover_bg": "#ffffff",
    "hover_text": "#191919",
    "hover_border": "#c8c8c8",
}
DARK = {
    "series": ["#338ced", "#e76624", "#00a888", "#d28e05"],
    "reference": "#9c9c9c",
    "positive": "#338ced",
    "negative": "#eb6263",
    "neutral": "#383838",
    "grid": "#2e2e2e",
    "text": "#efefef",
    "muted": "#9c9c9c",
    "hover_bg": "#2a2a2a",
    "hover_text": "#efefef",
    "hover_border": "#4a4a4a",
}
MAX_COMPARE = 4
# Room for the y tick labels plus its title, and the x tick labels (Plotly also grows these
# margins automatically when labels need more, via automargin).
MARGIN = {"l": 64, "r": 16, "t": 64, "b": 48}
ROLE_NAMES = {"model": "Model", "momentum_top50": "Top-50 momentum", "spy": "SPY"}


def palette(dark: bool = False) -> dict:
    return DARK if dark else LIGHT


def _layout(
    fig: go.Figure, title: str, p: dict, y_title: str = "", y_format: str = ""
) -> go.Figure:
    fig.update_layout(
        title={"text": title, "x": 0, "xanchor": "left", "font": {"size": 15}},
        margin=MARGIN,
        hovermode="x unified",
        hoverlabel={
            "bgcolor": p["hover_bg"],
            "bordercolor": p["hover_border"],
            "font": {"color": p["hover_text"], "size": 13},
        },
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.0, "x": 0, "title": None},
        font={"color": p["text"]},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor=p["grid"],
        ticks="outside",
        tickcolor=p["grid"],
        showticklabels=True,
        automargin=True,
        tickfont={"color": p["muted"]},
    )
    fig.update_yaxes(
        title={"text": y_title, "standoff": 12},
        automargin=True,
        tickfont={"color": p["muted"]},
        gridcolor=p["grid"],
        zeroline=True,
        zerolinecolor=p["muted"],
        zerolinewidth=1,
        tickformat=y_format,
    )
    return fig


LINE_HEIGHT = 420


def _dated(fig: go.Figure) -> go.Figure:
    """A time x-axis: a label each year, the full date in the hover header."""
    fig.update_xaxes(type="date", dtick="M12", tickformat="%Y", hoverformat="%b %d, %Y")
    return fig.update_layout(height=LINE_HEIGHT)


def _role_color(role: str, p: dict) -> str:
    return {"model": p["series"][0], "momentum_top50": p["series"][1]}.get(role, p["reference"])


def equity_chart(eq: pd.DataFrame, title: str, dark: bool = False) -> go.Figure:
    """Growth of $1: model, top-50 momentum and SPY (columns as saved in curves.parquet)."""
    p = palette(dark)
    fig = go.Figure()
    for role in ("model", "momentum_top50", "spy"):
        if role in eq:
            fig.add_scatter(
                x=eq.index,
                y=eq[role],
                name=ROLE_NAMES[role],
                mode="lines",
                line={"width": 2, "color": _role_color(role, p)},
                hovertemplate="%{y:$.2f}<extra>" + ROLE_NAMES[role] + "</extra>",
            )
    return _dated(_layout(fig, title, p, "Growth of $1", "$.2f"))


def drawdown_chart(dd: pd.DataFrame, title: str, dark: bool = False) -> go.Figure:
    """Fall from the running peak, for the same roles."""
    p = palette(dark)
    fig = go.Figure()
    for role in ("model", "spy"):
        if role in dd:
            fig.add_scatter(
                x=dd.index,
                y=dd[role],
                name=ROLE_NAMES[role],
                mode="lines",
                line={"width": 2, "color": _role_color(role, p)},
                hovertemplate="%{y:.1%}<extra>" + ROLE_NAMES[role] + "</extra>",
            )
    return _dated(_layout(fig, title, p, "Drawdown", ".0%"))


def multi_line_chart(
    series: dict[str, pd.Series],
    title: str,
    y_title: str,
    y_format: str = "",
    reference: pd.Series | None = None,
    reference_name: str = "SPY",
    dark: bool = False,
) -> go.Figure:
    """Up to four runs in fixed slot order, plus an optional grey reference line."""
    if len(series) > MAX_COMPARE:
        raise ValueError(f"at most {MAX_COMPARE} series, got {len(series)}")
    p = palette(dark)
    fig = go.Figure()
    fmt = "%{y:" + (y_format or ".3f") + "}"
    for color, (name, s) in zip(p["series"], series.items(), strict=False):
        fig.add_scatter(
            x=s.index,
            y=s.values,
            name=name,
            mode="lines",
            line={"width": 2, "color": color},
            hovertemplate=fmt + f"<extra>{name}</extra>",
        )
    if reference is not None:
        fig.add_scatter(
            x=reference.index,
            y=reference.values,
            name=reference_name,
            mode="lines",
            line={"width": 2, "color": p["reference"]},
            hovertemplate=fmt + f"<extra>{reference_name}</extra>",
        )
    fig = _layout(fig, title, p, y_title, y_format)
    dates = [s.index for s in series.values()] + (
        [reference.index] if reference is not None else []
    )
    if dates and all(isinstance(i, pd.DatetimeIndex) for i in dates):
        fig = _dated(fig)
    return fig


def signed_bar_chart(
    values: pd.Series, title: str, y_title: str, y_format: str = ".3f", dark: bool = False
) -> go.Figure:
    """Bars coloured by sign (blue above zero, red below), e.g. IC by year."""
    p = palette(dark)
    colors = [p["positive"] if v >= 0 else p["negative"] for v in values.fillna(0)]
    fig = go.Figure(
        go.Bar(
            x=[str(i) for i in values.index],
            y=values.values,
            marker={"color": colors},
            marker_cornerradius=4,
            hovertemplate="%{x}: %{y:" + y_format + "}<extra></extra>",
        )
    )
    fig.update_layout(bargap=0.35)
    return _layout(fig, title, p, y_title, y_format)


def decile_chart(values: pd.Series, title: str, dark: bool = False) -> go.Figure:
    """Mean 4-week return by prediction decile (1 = lowest prediction), one colour."""
    p = palette(dark)
    fig = go.Figure(
        go.Bar(
            x=[str(i) for i in values.index],
            y=values.values,
            marker={"color": p["series"][0]},
            marker_cornerradius=4,
            hovertemplate="Decile %{x}: %{y:.2%}<extra></extra>",
        )
    )
    fig.update_layout(bargap=0.3)
    fig.update_xaxes(title="Prediction decile (1 = lowest, 10 = highest)")
    return _layout(fig, title, p, "Mean 4-week return", ".1%")


def heatmap(
    table: pd.DataFrame,
    title: str,
    value_format: str = ".3f",
    dark: bool = False,
    zmax: float | None = None,
) -> go.Figure:
    """Diverging heatmap centred on zero: blue positive, red negative, grey at zero."""
    p = palette(dark)
    vals = table.to_numpy(dtype=float)
    finite = np.abs(vals[np.isfinite(vals)])
    bound = zmax if zmax is not None else (float(finite.max()) if finite.size else 1.0)
    bound = bound or 1.0
    fig = go.Figure(
        go.Heatmap(
            z=vals,
            x=[str(c) for c in table.columns],
            y=[str(i) for i in table.index],
            zmin=-bound,
            zmax=bound,
            zmid=0,
            colorscale=[[0, p["negative"]], [0.5, p["neutral"]], [1, p["positive"]]],
            xgap=2,
            ygap=2,
            hovertemplate="%{y} · %{x}: %{z:" + value_format + "}<extra></extra>",
            colorbar={"thickness": 10, "tickformat": value_format},
        )
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(height=max(320, 22 * len(table) + 120))
    return _layout(fig, title, p).update_layout(hovermode="closest")


def trials_chart(trials: pd.DataFrame, hurdle: pd.Series, title: str, dark: bool = False):
    """Each trial's Sharpe in run order, and the Sharpe luck alone would reach after N trials."""
    p = palette(dark)
    fig = go.Figure()
    fig.add_scatter(
        x=hurdle.index,
        y=hurdle.values,
        name="Luck hurdle",
        mode="lines",
        line={"width": 2, "color": p["reference"]},
        hovertemplate="After %{x} trials: %{y:.2f}<extra>Luck hurdle</extra>",
    )
    fig.add_scatter(
        x=trials["trial"],
        y=trials["sharpe"],
        name="Trial Sharpe",
        mode="markers",
        marker={"size": 10, "color": p["series"][0], "line": {"width": 2, "color": "white"}},
        text=trials["run"],
        hovertemplate="%{text}: Sharpe %{y:.2f}<extra></extra>",
    )
    fig.update_xaxes(title="Trial number")
    return _layout(fig, title, p, "Sharpe (validation)", ".2f").update_layout(hovermode="closest")
