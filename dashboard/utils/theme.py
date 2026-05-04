"""Thème visuel : palette Power BI sombre et composants stylés."""
import streamlit as st

PALETTE = {
    "bg": "#0E1E3A",
    "card": "#152346",
    "card_alt": "#1B2A4E",
    "accent": "#3FBFB0",
    "accent_2": "#1DD1A1",
    "accent_warm": "#E94560",
    "text": "#FFFFFF",
    "text_muted": "#8A9BB8",
    "grid": "#2A3A5E",
}

PLOTLY_TEMPLATE = {
    "layout": {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"color": PALETTE["text"], "family": "Segoe UI, sans-serif"},
        "colorway": [PALETTE["accent"], PALETTE["accent_2"], PALETTE["accent_warm"], "#5B8DEF"],
        "xaxis": {"gridcolor": PALETTE["grid"], "zerolinecolor": PALETTE["grid"]},
        "yaxis": {"gridcolor": PALETTE["grid"], "zerolinecolor": PALETTE["grid"]},
        "legend": {"bgcolor": "rgba(0,0,0,0)", "orientation": "h", "y": 1.1, "x": 0},
        "margin": {"l": 50, "r": 30, "t": 60, "b": 50},
    }
}


def inject_css() -> None:
    """Applique le thème global. À appeler en début de chaque page."""
    st.markdown(
        f"""
        <style>
            .stApp {{
                background: {PALETTE["bg"]};
                color: {PALETTE["text"]};
            }}
            section[data-testid="stSidebar"] > div {{
                background: {PALETTE["card_alt"]};
            }}
            h1, h2, h3, h4 {{
                color: {PALETTE["text"]};
                font-weight: 600;
                letter-spacing: -0.01em;
            }}
            .page-title {{
                text-align: center;
                font-size: 2.4rem;
                font-weight: 600;
                margin: 0.5rem 0 1.5rem 0;
            }}
            .kpi-card {{
                background: {PALETTE["card"]};
                border-radius: 16px;
                padding: 1.4rem 1.6rem;
                height: 100%;
                box-shadow: 0 1px 0 rgba(255,255,255,0.04);
            }}
            .kpi-value {{
                font-size: 2.6rem;
                font-weight: 300;
                color: {PALETTE["text"]};
                line-height: 1.1;
            }}
            .kpi-label {{
                font-size: 0.9rem;
                color: {PALETTE["text_muted"]};
                margin-top: 0.3rem;
            }}
            .panel {{
                background: {PALETTE["card"]};
                border-radius: 16px;
                padding: 1.4rem 1.6rem;
                margin-bottom: 1rem;
            }}
            .panel-title {{
                font-size: 1rem;
                font-weight: 600;
                color: {PALETTE["text"]};
                margin-bottom: 0.8rem;
            }}
            .stNumberInput input, .stTextInput input, .stSelectbox > div > div {{
                background: {PALETTE["card"]} !important;
                color: {PALETTE["text"]} !important;
                border: 1px solid {PALETTE["grid"]} !important;
                border-radius: 8px !important;
            }}
            div[data-baseweb="radio"] label {{
                color: {PALETTE["text"]} !important;
            }}
            .stButton > button {{
                background: {PALETTE["accent"]};
                color: {PALETTE["bg"]};
                border: none;
                border-radius: 8px;
                padding: 0.6rem 1.4rem;
                font-weight: 600;
                width: 100%;
            }}
            .stButton > button:hover {{
                background: {PALETTE["accent_2"]};
                color: {PALETTE["bg"]};
            }}
            div[data-testid="stMetricValue"] {{
                color: {PALETTE["accent"]};
                font-weight: 300;
            }}
            div[data-testid="stMetricLabel"] {{
                color: {PALETTE["text_muted"]};
            }}
            [data-testid="stHeader"] {{ background: transparent; }}
            footer, #MainMenu {{ visibility: hidden; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def kpi_card(label: str, value: str, container=None) -> None:
    """KPI card stylé Power BI : grosse valeur fine, libellé en dessous."""
    target = container if container is not None else st
    target.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-value">{value}</div>
            <div class="kpi-label">{label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_title(title: str) -> None:
    st.markdown(f'<div class="page-title">{title}</div>', unsafe_allow_html=True)
