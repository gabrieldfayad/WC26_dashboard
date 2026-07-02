"""Reusable Plotly chart builders shared across dashboard pages.

Color usage follows a fixed, colorblind-validated palette so the same
category always gets the same hue across charts. See ``_CATEGORICAL`` for
the ordered set (validated with the project's dark theme surface) and
``_GOLD_SEQUENTIAL`` for the magnitude ramp used in the goals heatmap.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Chart chrome matched to .streamlit/config.toml's dark theme.
_SURFACE = "#123524"
_INK_PRIMARY = "#F5F1E6"
_INK_MUTED = "#a9a89c"
_GRIDLINE = "#1f4030"

# Fixed-order categorical palette, colorblind-validated against the dark surface.
_CATEGORICAL: list[str] = [
    "#3987e5",  # blue
    "#c98500",  # gold
    "#199e70",  # aqua
    "#e66767",  # red
    "#9085e9",  # violet
    "#d95926",  # orange
    "#d55181",  # magenta
    "#008300",  # green
]

# Sequential ramp (recedes into the dark surface at low magnitude, bright gold at max).
_GOLD_SEQUENTIAL: list[list] = [
    [0.0, _SURFACE],
    [0.15, "#3d2800"],
    [0.35, "#6d4700"],
    [0.55, "#9c6600"],
    [0.75, "#c98500"],
    [1.0, "#f2d98f"],
]

# Reserved status colors — never reused for arbitrary series.
STATUS_GOOD = "#0ca30c"
STATUS_CRITICAL = "#d03b3b"
STATUS_NEUTRAL = "#898781"


def _base_layout(title: str) -> dict:
    """Shared Plotly layout: dark chrome, recessive gridlines, no dual axes.

    Args:
        title: Chart title text.

    Returns:
        A layout kwargs dict to spread into ``fig.update_layout``.
    """
    return {
        "title": title,
        "paper_bgcolor": _SURFACE,
        "plot_bgcolor": _SURFACE,
        "font": {"color": _INK_PRIMARY, "family": "system-ui, sans-serif"},
        "xaxis": {"gridcolor": _GRIDLINE, "linecolor": _GRIDLINE, "color": _INK_MUTED},
        "yaxis": {"gridcolor": _GRIDLINE, "linecolor": _GRIDLINE, "color": _INK_MUTED},
        "margin": {"l": 40, "r": 20, "t": 50, "b": 40},
        "legend": {"bgcolor": "rgba(0,0,0,0)"},
    }


def make_bar_chart(df: pd.DataFrame, x: str, y: str, title: str) -> go.Figure:
    """Build a horizontal bar chart ranked by value (e.g. top scorers).

    Args:
        df: Source data.
        x: Column with the numeric value to plot.
        y: Column with the category label (e.g. player or team name).
        title: Chart title.

    Returns:
        A Plotly figure ready for ``st.plotly_chart``.
    """
    ranked = df.sort_values(x, ascending=True)
    fig = px.bar(
        ranked,
        x=x,
        y=y,
        orientation="h",
        text=x,
        color_discrete_sequence=[_CATEGORICAL[1]],
    )
    fig.update_traces(
        texttemplate="%{text}",
        textposition="outside",
        marker_line_width=0,
        cliponaxis=False,
    )
    fig.update_layout(**_base_layout(title))
    fig.update_yaxes(title=None)
    fig.update_xaxes(title=None)
    return fig


def make_scatter_xg(df: pd.DataFrame, xg_col: str = "xg_avg", goals_col: str = "avg_goals_scored", team_col: str = "team") -> go.Figure:
    """Scatter xG vs actual goals, coloring over/under-performers vs the diagonal.

    Args:
        df: One row per team with expected-goals and actual-goals columns.
        xg_col: Column with average expected goals.
        goals_col: Column with average actual goals scored.
        team_col: Column with the team name.

    Returns:
        A Plotly figure with a reference diagonal and outlier annotations.
    """
    data = df.copy()
    data["delta"] = data[goals_col] - data[xg_col]
    data["performance"] = data["delta"].apply(
        lambda v: "Acima do esperado" if v > 0 else ("Abaixo do esperado" if v < 0 else "Conforme esperado")
    )

    fig = px.scatter(
        data,
        x=xg_col,
        y=goals_col,
        color="performance",
        color_discrete_map={
            "Acima do esperado": STATUS_GOOD,
            "Abaixo do esperado": STATUS_CRITICAL,
            "Conforme esperado": STATUS_NEUTRAL,
        },
        hover_name=team_col,
    )
    fig.update_traces(marker={"size": 10, "line": {"width": 1, "color": _SURFACE}})

    axis_max = float(max(data[xg_col].max(), data[goals_col].max())) * 1.1 if len(data) else 1.0
    fig.add_shape(
        type="line",
        x0=0,
        y0=0,
        x1=axis_max,
        y1=axis_max,
        line={"color": _INK_MUTED, "width": 1, "dash": "dot"},
    )

    outliers = data.reindex(data["delta"].abs().sort_values(ascending=False).index).head(5)
    for _, row in outliers.iterrows():
        fig.add_annotation(
            x=row[xg_col],
            y=row[goals_col],
            text=row[team_col],
            showarrow=False,
            yshift=12,
            font={"color": _INK_PRIMARY, "size": 11},
        )

    fig.update_layout(**_base_layout("xG esperado vs. Gols reais"))
    fig.update_xaxes(title="xG médio esperado")
    fig.update_yaxes(title="Gols médios marcados")
    return fig


def make_radar(team_stats: dict[str, float], title: str = "") -> go.Figure:
    """Build a 6-axis radar chart for a single team's profile.

    Args:
        team_stats: Mapping of the six dimensions (ataque, defesa, posse, xG,
            eficiência, fair play) to a 0-100 normalized score.
        title: Chart title, typically the team name.

    Returns:
        A Plotly polar figure.
    """
    categories = list(team_stats.keys())
    values = list(team_stats.values())
    # close the loop
    categories_closed = [*categories, categories[0]]
    values_closed = [*values, values[0]]

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=values_closed,
            theta=categories_closed,
            fill="toself",
            fillcolor="rgba(201,133,0,0.25)",
            line={"color": _CATEGORICAL[1], "width": 2},
            marker={"size": 6, "color": _CATEGORICAL[1]},
        )
    )
    fig.update_layout(
        title=title,
        paper_bgcolor=_SURFACE,
        font={"color": _INK_PRIMARY, "family": "system-ui, sans-serif"},
        polar={
            "bgcolor": _SURFACE,
            "radialaxis": {
                "visible": True,
                "range": [0, 100],
                "gridcolor": _GRIDLINE,
                "color": _INK_MUTED,
            },
            "angularaxis": {"gridcolor": _GRIDLINE, "color": _INK_PRIMARY},
        },
        showlegend=False,
        margin={"l": 40, "r": 40, "t": 50, "b": 40},
    )
    return fig


def make_heatmap_goals(df: pd.DataFrame, minute_col: str = "minute") -> go.Figure:
    """Build a heatmap of goal counts by 15-minute block (0-90+).

    Args:
        df: Event-level data with one row per goal and a minute column.
        minute_col: Column with the minute the goal was scored.

    Returns:
        A Plotly heatmap figure with a single sequential-gold row.
    """
    bins = [0, 15, 30, 45, 60, 75, 90, 200]
    labels = ["0-15", "16-30", "31-45", "46-60", "61-75", "76-90", "90+"]
    minutes = pd.to_numeric(df[minute_col], errors="coerce").dropna()
    blocks = pd.cut(minutes, bins=bins, labels=labels, right=True, include_lowest=True)
    counts = blocks.value_counts().reindex(labels, fill_value=0)

    fig = go.Figure(
        data=go.Heatmap(
            z=[counts.values],
            x=labels,
            y=["Gols"],
            colorscale=_GOLD_SEQUENTIAL,
            showscale=True,
            text=[counts.values],
            texttemplate="%{text}",
            textfont={"color": _INK_PRIMARY},
            colorbar={"tickfont": {"color": _INK_MUTED}},
        )
    )
    fig.update_layout(**_base_layout("Gols por faixa de minuto"))
    fig.update_yaxes(title=None, showticklabels=False)
    fig.update_xaxes(title="Minuto da partida")
    return fig
