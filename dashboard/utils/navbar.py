"""Barre de navigation horizontale partagée par toutes les pages."""
from streamlit_option_menu import option_menu
import streamlit as st

from utils.theme import PALETTE

PAGES = [
    {"label": "Vue d'ensemble", "icon": "grid-1x2", "path": "app.py"},
    {"label": "Simulateur", "icon": "sliders", "path": "pages/2_Simulateur.py"},
    {"label": "Modèles", "icon": "bar-chart", "path": "pages/3_Modeles.py"},
    {"label": "Canaux", "icon": "broadcast", "path": "pages/4_Canaux.py"},
]


def render(active: str) -> None:
    """Affiche la navbar et déclenche la navigation si l'utilisateur change de page.

    `active` doit être l'un des labels de PAGES (page courante).
    """
    labels = [p["label"] for p in PAGES]
    icons = [p["icon"] for p in PAGES]

    selected = option_menu(
        menu_title=None,
        options=labels,
        icons=icons,
        orientation="horizontal",
        default_index=labels.index(active),
        key=f"navbar_{active}",
        styles={
            "container": {
                "padding": "0.4rem 0.6rem",
                "background-color": PALETTE["card_alt"],
                "border-radius": "12px",
                "margin-bottom": "1.2rem",
            },
            "icon": {"color": PALETTE["text_muted"], "font-size": "1rem"},
            "nav-link": {
                "font-size": "0.95rem",
                "color": PALETTE["text_muted"],
                "text-align": "center",
                "padding": "0.6rem 1rem",
                "margin": "0 0.2rem",
                "border-radius": "8px",
                "--hover-color": PALETTE["card"],
            },
            "nav-link-selected": {
                "background-color": PALETTE["accent"],
                "color": PALETTE["bg"],
                "font-weight": "600",
            },
        },
    )

    if selected != active:
        target = next(p["path"] for p in PAGES if p["label"] == selected)
        st.switch_page(target)


def hide_default_nav() -> None:
    """Masque la navigation native dans la sidebar (on a notre navbar du haut)."""
    st.markdown(
        """
        <style>
            [data-testid="stSidebarNav"] { display: none; }
        </style>
        """,
        unsafe_allow_html=True,
    )
