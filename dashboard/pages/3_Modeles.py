"""Comparaison des modèles — performance, stabilité, diagnostic."""
import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils import navbar
from utils.api import OUTPUT_DIR, require_api
from utils.theme import PALETTE, PLOTLY_TEMPLATE, inject_css, kpi_card, page_title

st.set_page_config(
    page_title="Modèles — Marketing ROI",
    page_icon="",
    layout="wide",
    initial_sidebar_state="collapsed",
)

inject_css()
navbar.hide_default_nav()

st.markdown(
    """
    <style>
        section[data-testid="stSidebar"],
        button[data-testid="collapsedControl"] { display: none !important; }
        .block-container {
            padding-top: 0.6rem !important;
            padding-bottom: 0.2rem !important;
            padding-left: 2rem !important;
            padding-right: 2rem !important;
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
        .kpi-card { padding: 0.8rem 1rem !important; }
        .kpi-value { font-size: 1.75rem !important; }
        .page-title { font-size: 1.7rem !important; margin: 0.1rem 0 0.5rem 0 !important; }
        div[data-testid="stVerticalBlock"] > div { gap: 0.4rem !important; }
        div[data-testid="column"] { padding: 0 0.3rem !important; }
        div[data-testid="stPlotlyChart"] { margin: 0 !important; padding: 0 !important; }
        .justif-box {
            background: #152346;
            border-radius: 12px;
            padding: 0.65rem 1rem;
            font-size: 0.82rem;
            color: #8A9BB8;
            line-height: 1.5;
            margin-bottom: 0.5rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

require_api()
navbar.render(active="Modèles")

reg_path = os.path.join(OUTPUT_DIR, "model_comparison_regression.csv")
if not os.path.exists(reg_path):
    st.warning("Fichier `model_comparison_regression.csv` introuvable dans outputs/.")
    st.stop()

df_reg = pd.read_csv(reg_path)
best = df_reg.loc[df_reg["R²_test"].idxmax()]
gap = best["R²_train"] - best["R²_test"]
gap_label = "faible" if gap < 0.01 else "modéré" if gap < 0.05 else "élevé"

page_title("Comparaison des modèles")


# ─── KPIs du modèle final ───────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
kpi_card(f"Modèle final — {best['Model']}", f"R² {best['R²_test']:.4f}", c1)
kpi_card("RMSE test", f"{best['RMSE_test']:.3f}", c2)
kpi_card("MAE test", f"{best['MAE_test']:.3f}", c3)
kpi_card("Écart train/test", f"{gap:.4f} ({gap_label})", c4)

st.markdown(
    f'<div class="justif-box"><b>Justification :</b> {best["Model"]} offre le meilleur compromis '
    f'performance / stabilité parmi les 4 modèles testés. '
    f'Le Linear Regression sert de baseline ; les modèles à arbres capturent les non-linéarités ; '
    f'le MLP confirme sans surpasser. Écart train/test = {gap:.4f} → pas d\'overfitting marqué.</div>',
    unsafe_allow_html=True,
)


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
    }
    if extra:
        base.update(extra)
    return base


CHART_H = 210
col1, col2, col3 = st.columns(3, gap="medium")


# ── R² Train vs Test ─────────────────────────────────────────────────────────
with col1:
    st.markdown('<div class="chart-card"><div class="chart-title">R² Train vs Test — détection overfitting</div>', unsafe_allow_html=True)
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Train", x=df_reg["Model"], y=df_reg["R²_train"],
                         marker_color=PALETTE["accent"],
                         text=[f"{v:.4f}" for v in df_reg["R²_train"]],
                         textposition="outside", textfont=dict(size=9, color=PALETTE["text"]), cliponaxis=False))
    fig.add_trace(go.Bar(name="Test", x=df_reg["Model"], y=df_reg["R²_test"],
                         marker_color=PALETTE["accent_2"],
                         text=[f"{v:.4f}" for v in df_reg["R²_test"]],
                         textposition="outside", textfont=dict(size=9, color=PALETTE["text"]), cliponaxis=False))
    layout = _layout(CHART_H, "Modèle", "Coefficient R²")
    layout["barmode"] = "group"
    layout["showlegend"] = True
    layout["legend"] = {"orientation": "h", "y": 1.12, "x": 0, "bgcolor": "rgba(0,0,0,0)", "font": {"size": 10}}
    layout["yaxis"]["range"] = [0, 1.12]
    fig.update_layout(**layout)
    fig.update_xaxes(tickfont=dict(size=8))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)


# ── RMSE Test ────────────────────────────────────────────────────────────────
with col2:
    st.markdown('<div class="chart-card"><div class="chart-title">RMSE Test — erreur quadratique (plus bas = meilleur)</div>', unsafe_allow_html=True)
    fig = go.Figure(go.Bar(
        x=list(df_reg["Model"]), y=list(df_reg["RMSE_test"]),
        marker_color=PALETTE["accent_warm"],
        text=[f"{v:.3f}" for v in df_reg["RMSE_test"]],
        textposition="outside", textfont=dict(size=10, color=PALETTE["text"]), cliponaxis=False,
    ))
    layout = _layout(CHART_H, "Modèle", "RMSE (M€)")
    layout["showlegend"] = False
    layout["yaxis"]["range"] = [0, max(df_reg["RMSE_test"]) * 1.25]
    fig.update_layout(**layout)
    fig.update_xaxes(tickfont=dict(size=8))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)


# ── Cross-validation ──────────────────────────────────────────────────────────
cv_path = os.path.join(OUTPUT_DIR, "cross_validation_results.csv")
with col3:
    st.markdown('<div class="chart-card"><div class="chart-title">Validation croisée 5-fold — R² moyen ± écart-type</div>', unsafe_allow_html=True)
    if os.path.exists(cv_path):
        df_cv = pd.read_csv(cv_path)
        fig = go.Figure(go.Bar(
            x=list(df_cv["Model"]), y=list(df_cv["CV_R²_mean"]),
            marker_color=PALETTE["accent"],
            error_y=dict(type="data", array=list(df_cv["CV_R²_std"]), color=PALETTE["text_muted"], thickness=1.5),
            text=[f"{m:.4f}" for m in df_cv["CV_R²_mean"]],
            textposition="outside", textfont=dict(size=10, color=PALETTE["text"]), cliponaxis=False,
        ))
        layout = _layout(CHART_H, "Modèle", "R² moyen (5-fold CV)")
        layout["showlegend"] = False
        layout["yaxis"]["range"] = [0, 1.12]
        fig.update_layout(**layout)
        fig.update_xaxes(tickfont=dict(size=8))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("cross_validation_results.csv non trouvé.")
    st.markdown("</div>", unsafe_allow_html=True)


st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)


# ─── Diagnostic côte à côte ──────────────────────────────────────────────────
d1, d2 = st.columns(2, gap="medium")

with d1:
    st.markdown('<div class="chart-card"><div class="chart-title">Prédictions vs Valeurs réelles — alignement sur la diagonale idéale</div>', unsafe_allow_html=True)
    pred_path = os.path.join(OUTPUT_DIR, "09_pred_vs_actual.png")
    if os.path.exists(pred_path):
        st.image(pred_path, use_container_width=True)
    else:
        st.caption("09_pred_vs_actual.png non trouvé dans outputs/")
    st.markdown("</div>", unsafe_allow_html=True)

with d2:
    st.markdown('<div class="chart-card"><div class="chart-title">Analyse des résidus — distribution des erreurs de prédiction</div>', unsafe_allow_html=True)
    resid_path = os.path.join(OUTPUT_DIR, "10_residuals.png")
    if os.path.exists(resid_path):
        st.image(resid_path, use_container_width=True)
    else:
        st.caption("10_residuals.png non trouvé dans outputs/")
    st.markdown("</div>", unsafe_allow_html=True)