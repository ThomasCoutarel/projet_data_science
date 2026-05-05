import plotly.graph_objects as go
import streamlit as st

from utils import navbar
from utils.api import load_data, require_api
from utils.theme import PALETTE, PLOTLY_TEMPLATE, inject_css, kpi_card, page_title

st.set_page_config(
    page_title="Marketing ROI Optimizer",
    page_icon="",
    layout="wide",
    initial_sidebar_state="collapsed",
)

inject_css()
navbar.hide_default_nav()

st.markdown(
    """
    <style>
        /* Masquer sidebar + son bouton toggle complètement */
        section[data-testid="stSidebar"],
        button[data-testid="collapsedControl"] { display: none !important; }

        /* Comprimer les marges Streamlit au maximum */
        .block-container {
            padding-top: 0.6rem !important;
            padding-bottom: 0.2rem !important;
            padding-left: 2rem !important;
            padding-right: 2rem !important;
            max-width: 100% !important;
        }

        /* Carte pour chaque graphique */
        .chart-card {
            background: #152346;
            border-radius: 14px;
            padding: 0.9rem 1.1rem 0.5rem 1.1rem;
            height: 100%;
            box-sizing: border-box;
        }
        .chart-title {
            font-size: 0.88rem;
            font-weight: 700;
            color: #FFFFFF;
            margin-bottom: 0.1rem;
            letter-spacing: 0.01em;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        /* KPI cards plus compactes */
        .kpi-card {
            padding: 0.9rem 1.1rem !important;
        }
        .kpi-value {
            font-size: 2rem !important;
        }
        /* Titre de page plus compact */
        .page-title {
            font-size: 1.7rem !important;
            margin: 0.1rem 0 0.7rem 0 !important;
        }
        /* Supprimer les gaps Streamlit entre éléments */
        div[data-testid="stVerticalBlock"] > div { gap: 0.5rem !important; }
        div[data-testid="column"] { padding: 0 0.3rem !important; }
        /* Plotly chart sans marge interne */
        div[data-testid="stPlotlyChart"] { margin: 0 !important; padding: 0 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

require_api()
navbar.render(active="Vue d'ensemble")

df = load_data()

page_title("Vue d'ensemble — Performance Marketing")


# ─── KPIs ──────────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
kpi_card("Ventes moyennes", f"{df['Sales'].mean():.1f} M€", c1)
kpi_card("Budget moyen", f"{df['Total_Budget'].mean():.1f} M€", c2)
kpi_card("ROI moyen", f"{df['ROI'].mean():.2f}x", c3)
kpi_card("Campagnes analysées", f"{len(df):,}".replace(",", " "), c4)

st.markdown("<div style='height:0.7rem'></div>", unsafe_allow_html=True)


# ─── Axes layout helper ─────────────────────────────────────────────────────
def _layout(height: int, xtitle: str, ytitle: str, extra: dict | None = None) -> dict:
    base = {
        **PLOTLY_TEMPLATE["layout"],
        "height": height,
        "margin": {"l": 65, "r": 20, "t": 10, "b": 60},
        "xaxis": {
            "gridcolor": PALETTE["grid"],
            "zerolinecolor": PALETTE["grid"],
            "title": {"text": f"<b>{xtitle}</b>", "font": {"size": 11, "color": PALETTE["text_muted"]}},
            "tickfont": {"size": 9, "color": PALETTE["text_muted"]},
        },
        "yaxis": {
            "gridcolor": PALETTE["grid"],
            "zerolinecolor": PALETTE["grid"],
            "title": {"text": f"<b>{ytitle}</b>", "font": {"size": 11, "color": PALETTE["text_muted"]}},
            "tickfont": {"size": 10, "color": PALETTE["text_muted"]},
        },
        "showlegend": False,
    }
    if extra:
        base.update(extra)
    return base


# Hauteur calibrée pour tenir sur 15" (1080px écran, ~760px utile après navbar+kpis)
CHART_H = 255

left, right = st.columns(2, gap="medium")


# ── Graphique 1 : Distribution des ventes ──────────────────────────────────
with left:
    st.markdown('<div class="chart-card"><div class="chart-title">Distribution des ventes par tranche (M€)</div>', unsafe_allow_html=True)

    import numpy as np

    bin_size = 25
    max_sales = float(df["Sales"].max())
    bin_edges = np.arange(0, max_sales + bin_size, bin_size)
    counts, _ = np.histogram(df["Sales"], bins=bin_edges)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    fig = go.Figure(go.Bar(
        x=bin_centers, y=counts,
        width=bin_size * 0.85,
        marker=dict(color=PALETTE["accent"], line=dict(color=PALETTE["bg"], width=1)),
        text=counts,
        textposition="outside",
        textfont=dict(size=10, color=PALETTE["text"]),
        cliponaxis=False,
    ))
    layout = _layout(CHART_H, "Volume de ventes (M€)", "Nombre de campagnes")
    layout["yaxis"]["range"] = [0, max(counts) * 1.18]
    fig.update_layout(**layout)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)


# ── Graphique 2 : ROI moyen par canal ──────────────────────────────────────
with right:
    st.markdown('<div class="chart-card"><div class="chart-title">ROI moyen par canal (M€ ventes générées / M€ investis)</div>', unsafe_allow_html=True)

    from sklearn.linear_model import LinearRegression
    
    X = df[["TV", "Radio", "Social Media"]].values
    y = df["Sales"].values
    lr = LinearRegression().fit(X, y)
    
    channel_roi = {
        "TV": round(lr.coef_[0], 2),
        "Radio": round(lr.coef_[1], 2),
        "Social Media": round(lr.coef_[2], 2),
    }

    sorted_items = sorted(channel_roi.items(), key=lambda kv: kv[1])
    labels_y = [k for k, _ in sorted_items]
    values_x = [v for _, v in sorted_items]

    fig = go.Figure(go.Bar(
        x=values_x, y=labels_y,
        orientation="h",
        marker_color=[PALETTE["accent_warm"], PALETTE["accent"], PALETTE["accent_2"]],
        text=[f"{v:.2f}x" for v in values_x],
        textposition="outside",
        textfont=dict(size=13, color=PALETTE["text"]),
        cliponaxis=False,
    ))
    layout = _layout(CHART_H, "ROI moyen", "Canal marketing")
    layout["xaxis"]["showticklabels"] = False
    layout["xaxis"]["range"] = [0, max(values_x) * 1.20]
    layout["yaxis"]["tickfont"] = {"size": 13, "color": PALETTE["text"]}
    layout["margin"] = {"l": 90, "r": 20, "t": 10, "b": 60}
    fig.update_layout(**layout)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)