"""Couche d'accès à l'API FastAPI et au CSV source."""
from __future__ import annotations

import os
from typing import Optional

import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")
DATA_PATH = os.environ.get(
    "DATA_PATH",
    os.path.join(os.path.dirname(__file__), "..","..", "data", "marketing_and_sales.csv"),
)
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "outputs")

INFLUENCERS = ["Nano", "Micro", "Macro", "Mega"]


def check_api() -> tuple[bool, Optional[str]]:
    try:
        resp = requests.get(f"{API_URL}/health", timeout=3)
        if resp.status_code == 200:
            data = resp.json()
            return data.get("model_loaded", False), data.get("model_name")
    except requests.RequestException:
        return False, None
    return False, None


def predict(tv: float, radio: float, social: float, influencer: str) -> dict:
    """Appelle POST /predict. Lève une exception explicite en cas d'erreur."""
    resp = requests.post(
        f"{API_URL}/predict",
        json={"TV": tv, "Radio": radio, "Social_Media": social, "Influencer": influencer},
        timeout=5,
    )
    if resp.status_code != 200:
        detail = resp.json().get("detail", "Erreur inconnue")
        raise RuntimeError(f"API {resp.status_code} : {detail}")
    return resp.json()


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()
    df = df.dropna(subset=["Sales"]).copy()
    for col in ["TV", "Radio", "Social Media"]:
        df[col] = df[col].fillna(df[col].median())
    df["Influencer"] = df["Influencer"].str.strip()
    df = df[df["Influencer"].isin(INFLUENCERS)]
    df["Total_Budget"] = df["TV"] + df["Radio"] + df["Social Media"]
    df["ROI"] = df["Sales"] / df["Total_Budget"]
    return df.reset_index(drop=True)


def require_api() -> str:
    """Garde commune à toutes les pages : stoppe si l'API est down."""
    ok, model_name = check_api()
    if not ok:
        st.error("L'API n'est pas accessible.")
        st.markdown(
            f"Démarrer l'API depuis la racine du projet :\n\n"
            f"```bash\nuvicorn api.main:app --reload --port 8000\n```\n\n"
            f"Documentation : `{API_URL}/docs`"
        )
        st.stop()
    return model_name or "N/A"
