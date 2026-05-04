"""Simulateur de scénario — saisie et prédiction en temps réel."""
import plotly.graph_objects as go
import streamlit as st

from utils import navbar
from utils.api import INFLUENCERS, predict, require_api
from utils.theme import PALETTE, PLOTLY_TEMPLATE, inject_css, kpi_card, page_title

st.set_page_config(
    page_title="Simulateur — Marketing ROI",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()
navbar.hide_default_nav()

st.markdown(
    """
    <style>
        button[data-testid="collapsedControl"] { display: none !important; }
        .block-container {
            padding-top: 0.6rem !important;
            padding-bottom: 0.2rem !important;
            padding-left: 1.5rem !important;
            padding-right: 1.5rem !important;
            max-width: 100% !important;
        }
        .chart-card {
            background: #152346;
            border-radius: 14px;
            padding: 0.9rem 1.1rem 0.5rem 1.1rem;
            height: 100%;
        }
        .chart-title {
            font-size: 0.88rem;
            font-weight: 700;
            color: #FFFFFF;
            margin-bottom: 0.1rem;
        }
        .kpi-card { padding: 0.9rem 1.1rem !important; }
        .kpi-value { font-size: 1.85rem !important; }
        .page-title { font-size: 1.7rem !important; margin: 0.1rem 0 0.6rem 0 !important; }
        div[data-testid="stVerticalBlock"] > div { gap: 0.4rem !important; }
        div[data-testid="column"] { padding: 0 0.3rem !important; }
        div[data-testid="stPlotlyChart"] { margin: 0 !important; padding: 0 !important; }
        /* Sidebar inputs compacts */
        section[data-testid="stSidebar"] { width: 260px !important; }
        section[data-testid="stSidebar"] .stNumberInput { margin-bottom: 0.3rem !important; }
        section[data-testid="stSidebar"] label { font-size: 0.82rem !important; margin-bottom: 0 !important; }
        section[data-testid="stSidebar"] input { padding: 0.3rem 0.5rem !important; font-size: 0.9rem !important; }
        section[data-testid="stSidebar"] .stButton > button { margin-top: 0.4rem !important; padding: 0.45rem !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

model_name = require_api()
navbar.render(active="Simulateur")


# ─── Sidebar : inputs ───────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Simulateur")
    st.caption("Prédictions via l'API (POST /predict)")
    tv     = st.number_input("Budget TV (M€)",           0.0, 200.0, 80.0,  1.0)
    radio  = st.number_input("Budget Radio (M€)",        0.0, 100.0, 20.0,  0.5)
    social = st.number_input("Budget Social Media (M€)", 0.0,  50.0,  9.5, 0.25)
    st.markdown("**Influenceur**")
    influencer = st.radio("Influenceur", INFLUENCERS, index=3, label_visibility="collapsed", horizontal=True)
    submit = st.button("Prédire les ventes")
    st.caption(f"Modèle actif : {model_name}")


page_title("Simulateur de scénario")

# ─── Calcul prédiction ──────────────────────────────────────────────────────
if "last_scenario" not in st.session_state:
    st.session_state.last_scenario = None

if submit or st.session_state.last_scenario is None:
    try:
        result = predict(tv, radio, social, influencer)
        st.session_state.last_scenario = {
            "inputs": {"TV": tv, "Radio": radio, "Social": social, "Influencer": influencer},
            "result": result,
        }
    except RuntimeError as exc:
        st.error(str(exc))
        st.stop()

inputs = st.session_state.last_scenario["inputs"]
result = st.session_state.last_scenario["result"]


# ─── KPIs résultats ─────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
kpi_card("Ventes prédites",  f"{result['predicted_sales']:.1f} M€",  c1)
kpi_card("Budget total",     f"{result['total_budget']:.1f} M€",     c2)
kpi_card("ROI estimé",       f"{result['estimated_roi']:.2f}x",      c3)
kpi_card("Influenceur",      inputs["Influencer"],                    c4)

st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)


def _layout(height, xtitle, ytitle, extra=None):
    base = {
        **PLOTLY_TEMPLATE["layout"],
        "height": height,
        "margin": {"l": 65, "r": 20, "t": 10, "b": 55},
        "xaxis": {
            "gridcolor": PALETTE["grid"], "zerolinecolor": PALETTE["grid"],
            "title": {"text": f"<b>{xtitle}</b>", "font": {"size": 11, "color": PALETTE["text_muted"]}},
            "tickfont": {"size": 10, "color": PALETTE["text_muted"]},
        },
        "yaxis": {
            "gridcolor": PALETTE["grid"], "zerolinecolor": PALETTE["grid"],
            "title": {"text": f"<b>{ytitle}</b>", "font": {"size": 11, "color": PALETTE["text_muted"]}},
            "tickfont": {"size": 10, "color": PALETTE["text_muted"]},
        },
        "showlegend": False,
    }
    if extra:
        base.update(extra)
    return base


CHART_H = 260
left, right = st.columns(2, gap="medium")


# ── Répartition du budget ────────────────────────────────────────────────────
with left:
    st.markdown('<div class="chart-card"><div class="chart-title">Répartition du budget saisi (M€)</div>', unsafe_allow_html=True)
    labels = ["TV", "Radio", "Social Media"]
    values = [inputs["TV"], inputs["Radio"], inputs["Social"]]
    fig = go.Figure(go.Pie(
        values=values, labels=labels, hole=0.55,
        marker=dict(colors=[PALETTE["accent"], PALETTE["accent_2"], PALETTE["accent_warm"]]),
        textinfo="label+percent+value",
        texttemplate="%{label}<br><b>%{value:.1f} M€</b><br>%{percent}",
        textfont=dict(size=12, color=PALETTE["text"]),
        showlegend=False,
        insidetextorientation="auto",
    ))
    donut_layout = {k: v for k, v in PLOTLY_TEMPLATE["layout"].items() if k != "margin"}
    donut_layout["height"] = CHART_H
    donut_layout["margin"] = {"l": 10, "r": 10, "t": 10, "b": 10}
    fig.update_layout(**donut_layout)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)


# ── Comparaison actuel vs +20% Social ────────────────────────────────────────
with right:
    st.markdown('<div class="chart-card"><div class="chart-title">Scénario actuel vs +20% Social Media — Ventes (M€) et ROI</div>', unsafe_allow_html=True)
    try:
        alt = predict(inputs["TV"], inputs["Radio"], inputs["Social"] * 1.20, inputs["Influencer"])
    except RuntimeError as exc:
        st.error(str(exc))
        alt = None

    if alt:
        categories = ["Ventes (M€)", "ROI"]
        vals_current = [result["predicted_sales"], result["estimated_roi"]]
        vals_alt     = [alt["predicted_sales"],    alt["estimated_roi"]]

        fig = go.Figure()
        fig.add_trace(go.Bar(
            name="Actuel", x=categories, y=vals_current,
            marker_color=PALETTE["accent"],
            text=[f"{v:.2f}" for v in vals_current],
            textposition="outside",
            textfont=dict(size=12, color=PALETTE["text"]),
            cliponaxis=False,
        ))
        fig.add_trace(go.Bar(
            name="+20% Social", x=categories, y=vals_alt,
            marker_color=PALETTE["accent_2"],
            text=[f"{v:.2f}" for v in vals_alt],
            textposition="outside",
            textfont=dict(size=12, color=PALETTE["text"]),
            cliponaxis=False,
        ))
        layout = _layout(CHART_H, "Indicateur", "Valeur")
        layout["barmode"] = "group"
        layout["showlegend"] = True
        layout["legend"] = {"orientation": "h", "y": 1.08, "x": 0, "bgcolor": "rgba(0,0,0,0)", "font": {"size": 11}}
        layout["yaxis"]["range"] = [0, max(max(vals_current), max(vals_alt)) * 1.22]
        fig.update_layout(**layout)
        st.plotly_chart(fig, use_container_width=True)

        delta = alt["predicted_sales"] - result["predicted_sales"]
        st.caption(f"+20% Social Media ({inputs['Social']:.1f} → {inputs['Social']*1.2:.1f} M€) → delta ventes : {delta:+.2f} M€")
    st.markdown("</div>", unsafe_allow_html=True)