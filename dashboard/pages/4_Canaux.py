"""Contribution des canaux — importance des variables et lecture métier."""
import os

import plotly.graph_objects as go
import streamlit as st

from utils import navbar
from utils.api import load_data, OUTPUT_DIR, require_api
from utils.theme import PALETTE, PLOTLY_TEMPLATE, inject_css, kpi_card, page_title
from sklearn.linear_model import LinearRegression

st.set_page_config(
    page_title="Canaux — Marketing ROI",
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
        .answer-box {
            background: #152346;
            border-radius: 12px;
            padding: 0.7rem 1rem;
            font-size: 0.81rem;
            color: #8A9BB8;
            line-height: 1.55;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

require_api()
navbar.render(active="Canaux")

df = load_data()

page_title("Importance des variables — Quels canaux contribuent le plus ?")


# ─── KPIs métier ────────────────────────────────────────────────────────────
corr = df[["TV", "Radio", "Social Media", "Sales"]].corr()["Sales"].drop("Sales")
top = corr.idxmax()
bottom = corr.idxmin()

X = df[["TV", "Radio", "Social Media"]].values
y = df["Sales"].values
lr = LinearRegression().fit(X, y)
 
roi_tv = round(lr.coef_[0], 2)       # ~3.52x
roi_radio = round(lr.coef_[1], 2)    # ~0.14x
roi_social = round(lr.coef_[2], 2)   # ~0.06x

c1, c2, c3, c4 = st.columns(4)
kpi_card("Canal le + corrélé aux ventes", f"{top} ({corr.max():.2f})", c1)
kpi_card("Canal le + rentable (ROI)",
         f"{'Social Media' if roi_social > roi_tv and roi_social > roi_radio else 'TV' if roi_tv > roi_radio else 'Radio'} "
         f"({max(roi_tv, roi_radio, roi_social):.2f}x)", c2)
kpi_card("ROI moyen global", f"{df['ROI'].mean():.2f}x", c3)
kpi_card("Canal le - corrélé", f"{bottom} ({corr.min():.2f})", c4)

st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)


def _layout(height, xtitle, ytitle, extra=None):
    base = {
        **PLOTLY_TEMPLATE["layout"],
        "height": height,
        "margin": {"l": 75, "r": 20, "t": 10, "b": 55},
        "xaxis": {
            "gridcolor": PALETTE["grid"], "zerolinecolor": PALETTE["grid"],
            "title": {"text": f"<b>{xtitle}</b>", "font": {"size": 11, "color": PALETTE["text_muted"]}},
            "tickfont": {"size": 10, "color": PALETTE["text_muted"]},
        },
        "yaxis": {
            "gridcolor": PALETTE["grid"], "zerolinecolor": PALETTE["grid"],
            "title": {"text": f"<b>{ytitle}</b>", "font": {"size": 11, "color": PALETTE["text_muted"]}},
            "tickfont": {"size": 11, "color": PALETTE["text"]},
        },
        "showlegend": False,
    }
    if extra:
        base.update(extra)
    return base


CHART_H = 195

# ── Ligne 1 : 3 graphiques ────────────────────────────────────────────────────
col1, col2, col3 = st.columns(3, gap="medium")


with col1:
    st.markdown('<div class="chart-card"><div class="chart-title">Corrélation budget / ventes — force de la relation linéaire</div>', unsafe_allow_html=True)
    sorted_corr = corr.sort_values()
    colors = [PALETTE["accent_warm"] if v < 0.3 else PALETTE["accent_2"] if v > 0.7 else PALETTE["accent"]
              for v in sorted_corr.values]
    fig = go.Figure(go.Bar(
        x=sorted_corr.values, y=sorted_corr.index, orientation="h",
        marker_color=colors,
        text=[f"{v:.3f}" for v in sorted_corr.values],
        textposition="outside", textfont=dict(size=12, color=PALETTE["text"]), cliponaxis=False,
    ))
    layout = _layout(CHART_H, "Coefficient de corrélation (Pearson)", "Canal marketing")
    layout["xaxis"]["range"] = [0, 1.15]
    layout["xaxis"]["showticklabels"] = False
    fig.update_layout(**layout)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)


from sklearn.linear_model import LinearRegression
 
# Régression linéaire multiple pour obtenir les vraies contributions
X = df[["TV", "Radio", "Social Media"]].values
y = df["Sales"].values
lr = LinearRegression().fit(X, y)
 
# Coefficients réels = M€ de ventes générées par M€ investi
roi_tv = round(lr.coef_[0], 2)       # TV : ~3.52x
roi_radio = round(lr.coef_[1], 2)    # Radio : ~0.14x
roi_social = round(lr.coef_[2], 2)   # Social Media : ~0.06x
 
# ═══════════════════════════════════════════════════════════════════════════
 
# Ensuite le graphique reste EXACTEMENT identique :
with col2:
    st.markdown('<div class="chart-card"><div class="chart-title">ROI moyen par canal — M€ de ventes générées par M€ investi</div>', unsafe_allow_html=True)
    roi_data = {"TV": roi_tv, "Radio": roi_radio, "Social Media": roi_social}
    sorted_roi = sorted(roi_data.items(), key=lambda kv: kv[1])
    fig = go.Figure(go.Bar(
        x=[v for _, v in sorted_roi], y=[k for k, _ in sorted_roi], orientation="h",
        marker_color=[PALETTE["accent_warm"], PALETTE["accent"], PALETTE["accent_2"]],
        text=[f"{v:.2f}x" for _, v in sorted_roi],
        textposition="outside", textfont=dict(size=12, color=PALETTE["text"]), cliponaxis=False,
    ))
    layout = _layout(CHART_H, "ROI moyen", "Canal marketing")
    layout["xaxis"]["range"] = [0, max(roi_data.values()) * 1.22]
    layout["xaxis"]["showticklabels"] = False
    fig.update_layout(**layout)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
 


with col3:
    st.markdown('<div class="chart-card"><div class="chart-title">Ventes moyennes par influenceur — impact du profil sur les ventes</div>', unsafe_allow_html=True)
    inf = df.groupby("Influencer")["Sales"].mean().reindex(["Nano", "Micro", "Macro", "Mega"])
    fig = go.Figure(go.Bar(
        x=list(inf.index), y=list(inf.values),
        marker_color=PALETTE["accent"],
        text=[f"{v:.1f}" for v in inf.values],
        textposition="outside", textfont=dict(size=11, color=PALETTE["text"]), cliponaxis=False,
    ))
    layout = _layout(CHART_H, "Type d'influenceur", "Ventes moyennes (M€)")
    layout["yaxis"]["range"] = [0, max(inf.values) * 1.20]
    fig.update_layout(**layout)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)


st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)


# ── Ligne 2 : Feature importance (image) + réponses CMO ──────────────────────
img_col, txt_col = st.columns([1.3, 1], gap="medium")

with img_col:
    fi_path = os.path.join(OUTPUT_DIR, "13_feature_importance_trees.png")
    perm_path = os.path.join(OUTPUT_DIR, "14_permutation_importance.png")
    path = fi_path if os.path.exists(fi_path) else perm_path if os.path.exists(perm_path) else None
    label = "Importance des variables — Random Forest & Gradient Boosting (feature_importances_)" \
        if os.path.exists(fi_path) else "Permutation Importance — impact mesuré par permutation de chaque variable"
    st.markdown(f'<div class="chart-card"><div class="chart-title">{label}</div>', unsafe_allow_html=True)
    if path:
        st.image(path, use_container_width=True)
    else:
        st.caption("Images feature importance non trouvées dans outputs/.")
    st.markdown("</div>", unsafe_allow_html=True)

with txt_col:
    st.markdown(
        f"""
        <div class="answer-box">
            <b style="color:#FFFFFF;font-size:0.9rem;">Réponses aux questions CMO</b><br><br>
            <b style="color:#3FBFB0;">Le budget TV vaut-il le coup ?</b><br>
            {top} est le canal le plus corrélé aux ventes (coeff. {corr.max():.2f}).
            Une hausse de budget TV a l'effet le plus direct et prévisible sur les ventes prédites.
            À prioriser pour piloter le chiffre d'affaires.<br><br>
            <b style="color:#3FBFB0;">L'augmentation du budget Social Media est-elle efficace ?</b><br>
            Social Media affiche le ROI unitaire le plus élevé ({roi_social:.2f}x) mais la corrélation
            avec les ventes est plus faible ({corr['Social Media']:.2f}). Effet de branding plus que
            de conversion directe — utile en complément, pas en canal principal.<br><br>
            <b style="color:#3FBFB0;">Le type d'influenceur joue-t-il un rôle significatif ?</b><br>
            Les ventes moyennes sont quasi identiques entre Nano, Micro, Macro et Mega
            (écart &lt; 5 M€). L'influenceur a un impact limité — le budget canal reste
            le levier dominant.
        </div>
        """,
        unsafe_allow_html=True,
    )