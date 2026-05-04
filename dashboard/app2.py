"""Marketing ROI Optimizer — Vue d'ensemble.

Architecture : Dashboard (front) -> API FastAPI -> Modèle scikit-learn.
Lancement :
    Terminal 1 : uvicorn api.main:app --reload --port 8000
    Terminal 2 : streamlit run dashboard/app.py
"""
import plotly.express as px
import streamlit as st

from utils.api import load_data, require_api
from utils.theme import PALETTE, PLOTLY_TEMPLATE, inject_css, kpi_card, page_title

st.set_page_config(
    page_title="Marketing ROI Optimizer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

inject_css()
require_api()

df = load_data()

page_title("Vue d'ensemble — Performance Marketing")

cols = st.columns(4)
kpi_card("Ventes moyennes", f"{df['Sales'].mean():.1f} M€", cols[0])
kpi_card("Budget moyen", f"{df['Total_Budget'].mean():.1f} M€", cols[1])
kpi_card("ROI moyen", f"{df['ROI'].mean():.2f}x", cols[2])
kpi_card("Campagnes", f"{len(df):,}".replace(",", " "), cols[3])

st.write("")

left, right = st.columns([1.2, 1])

with left:
    st.markdown('<div class="panel-title">Distribution des ventes</div>', unsafe_allow_html=True)
    fig = px.histogram(df, x="Sales", nbins=40, color_discrete_sequence=[PALETTE["accent"]])
    fig.update_layout(**PLOTLY_TEMPLATE["layout"], height=380, bargap=0.05,
                      xaxis_title="Ventes (M€)", yaxis_title="Fréquence")
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.markdown('<div class="panel-title">ROI moyen par canal (M€ de ventes / M€ investi)</div>',
                unsafe_allow_html=True)
    channel_roi = (df[["TV", "Radio", "Social Media", "Sales"]]
                   .assign(TV_roi=lambda d: d["Sales"] / d["TV"].replace(0, 1),
                           Radio_roi=lambda d: d["Sales"] / d["Radio"].replace(0, 1),
                           Social_roi=lambda d: d["Sales"] / d["Social Media"].replace(0, 1))
                   [["TV_roi", "Radio_roi", "Social_roi"]].mean()
                   .rename({"TV_roi": "TV", "Radio_roi": "Radio", "Social_roi": "Social Media"}))
    fig = px.bar(x=channel_roi.values, y=channel_roi.index, orientation="h",
                 color=channel_roi.index,
                 color_discrete_sequence=[PALETTE["accent"], PALETTE["accent_2"], PALETTE["accent_warm"]])
    fig.update_layout(**PLOTLY_TEMPLATE["layout"], height=380, showlegend=False,
                      xaxis_title="ROI (Sales / budget canal)", yaxis_title=None)
    fig.update_traces(texttemplate="%{x:.2f}x", textposition="outside")
    st.plotly_chart(fig, use_container_width=True)

st.write("")

bottom_left, bottom_right = st.columns(2)

with bottom_left:
    st.markdown('<div class="panel-title">Répartition des performances</div>', unsafe_allow_html=True)
    q1, q2 = df["Sales"].quantile([0.33, 0.66])
    df_seg = df.assign(
        Performance=lambda d: d["Sales"].apply(
            lambda v: "Low" if v <= q1 else ("Medium" if v <= q2 else "High")
        )
    )
    counts = df_seg["Performance"].value_counts().reindex(["High", "Medium", "Low"])
    fig = px.pie(values=counts.values, names=counts.index, hole=0.55,
                 color_discrete_sequence=[PALETTE["accent_2"], PALETTE["accent"], PALETTE["accent_warm"]])
    fig.update_layout(**PLOTLY_TEMPLATE["layout"], height=360)
    st.plotly_chart(fig, use_container_width=True)

with bottom_right:
    st.markdown('<div class="panel-title">Ventes moyennes par type d\'influenceur</div>',
                unsafe_allow_html=True)
    inf_stats = df.groupby("Influencer")["Sales"].mean().reindex(["Nano", "Micro", "Macro", "Mega"])
    fig = px.bar(x=inf_stats.index, y=inf_stats.values,
                 color=inf_stats.index,
                 color_discrete_sequence=[PALETTE["accent"]] * 4)
    fig.update_layout(**PLOTLY_TEMPLATE["layout"], height=360, showlegend=False,
                      xaxis_title=None, yaxis_title="Ventes moyennes (M€)")
    fig.update_traces(texttemplate="%{y:.1f}", textposition="outside")
    st.plotly_chart(fig, use_container_width=True)