"""Charts réutilisables avec valeurs toujours visibles (pas besoin de hover)."""
from __future__ import annotations

import plotly.graph_objects as go

from utils.theme import PALETTE, PLOTLY_TEMPLATE

DEFAULT_LAYOUT = PLOTLY_TEMPLATE["layout"]


def _layout(height: int, title: str | None, extra: dict) -> dict:
    """Construit le dict de layout sans inclure title si None (évite 'undefined')."""
    base = {**DEFAULT_LAYOUT, "height": height, **extra}
    if title:
        base["title"] = title
    return base


def horizontal_bar(values, labels, fmt: str = "{:.2f}", color: str = None,
                   title: str = None, xaxis: str = None, height: int = 320) -> go.Figure:
    color = color or PALETTE["accent"]
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h",
        marker_color=color,
        text=[fmt.format(v) for v in values],
        textposition="outside",
        textfont=dict(size=13, color=PALETTE["text"]),
        cliponaxis=False,
    ))
    fig.update_layout(**_layout(height, title, {"xaxis_title": xaxis, "yaxis_title": None, "showlegend": False}))
    fig.update_xaxes(showticklabels=False)
    return fig


def vertical_bar(x, y, fmt: str = "{:.1f}", color: str | list = None,
                 title: str = None, yaxis: str = None, height: int = 320) -> go.Figure:
    color = color or PALETTE["accent"]
    fig = go.Figure(go.Bar(
        x=x, y=y,
        marker_color=color,
        text=[fmt.format(v) for v in y],
        textposition="outside",
        textfont=dict(size=13, color=PALETTE["text"]),
        cliponaxis=False,
    ))
    fig.update_layout(**_layout(height, title, {"xaxis_title": None, "yaxis_title": yaxis, "showlegend": False}))
    return fig


def grouped_bar(x, series: dict[str, list[float]], colors: list[str] = None,
                fmt: str = "{:.3f}", title: str = None, yaxis: str = None,
                height: int = 360) -> go.Figure:
    colors = colors or [PALETTE["accent"], PALETTE["accent_2"], PALETTE["accent_warm"]]
    fig = go.Figure()
    for (name, values), color in zip(series.items(), colors):
        fig.add_trace(go.Bar(
            name=name, x=x, y=values,
            marker_color=color,
            text=[fmt.format(v) for v in values],
            textposition="outside",
            textfont=dict(size=12, color=PALETTE["text"]),
            cliponaxis=False,
        ))
    fig.update_layout(**_layout(height, title, {"barmode": "group", "yaxis_title": yaxis}))
    return fig


def donut(values, labels, colors: list[str] = None, height: int = 320) -> go.Figure:
    colors = colors or [PALETTE["accent"], PALETTE["accent_2"], PALETTE["accent_warm"]]
    fig = go.Figure(go.Pie(
        values=values, labels=labels, hole=0.55,
        marker=dict(colors=colors),
        textinfo="label+percent",
        textfont=dict(size=13, color=PALETTE["text"]),
        showlegend=False,
    ))
    fig.update_layout(**DEFAULT_LAYOUT, height=height)
    return fig