"""
Module de préparation et nettoyage des données marketing.
Gère le chargement, nettoyage, feature engineering et splitting des données.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
import os


def load_data(filepath: str) -> pd.DataFrame:
    """Charge le dataset marketing depuis un fichier CSV."""
    df = pd.read_csv(filepath)
    df.columns = df.columns.str.strip()
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Nettoie les données :
    - Supprime les lignes avec valeurs manquantes sur la cible (Sales)
    - Impute les valeurs manquantes des features numériques par la médiane
    - Vérifie la cohérence des catégories Influencer
    """
    df = df.copy()

    # Supprimer les lignes où Sales est manquant
    df = df.dropna(subset=["Sales"])

    # Imputation par la médiane pour les features numériques
    for col in ["TV", "Radio", "Social Media"]:
        if df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)

    # Vérifier et nettoyer Influencer
    valid_influencers = ["Mega", "Macro", "Micro", "Nano"]
    df["Influencer"] = df["Influencer"].str.strip()
    df = df[df["Influencer"].isin(valid_influencers)]

    # Reset index
    df = df.reset_index(drop=True)
    return df


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Crée des features supplémentaires pour enrichir le modèle :
    - Total_Budget : somme des budgets
    - ROI : Sales / Total_Budget
    - TV_Share, Radio_Share, Social_Share : part relative de chaque canal
    - Performance_Label : classification High/Medium/Low basée sur quantiles de Sales
    """
    df = df.copy()

    # Budget total
    df["Total_Budget"] = df["TV"] + df["Radio"] + df["Social Media"]

    # ROI
    df["ROI"] = df["Sales"] / df["Total_Budget"]
    df["ROI"] = df["ROI"].replace([np.inf, -np.inf], np.nan)
    df["ROI"] = df["ROI"].fillna(df["ROI"].median())

    # Parts relatives des canaux
    df["TV_Share"] = df["TV"] / df["Total_Budget"]
    df["Radio_Share"] = df["Radio"] / df["Total_Budget"]
    df["Social_Share"] = df["Social Media"] / df["Total_Budget"]

    # Label de performance (pour classification)
    q33 = df["Sales"].quantile(0.33)
    q66 = df["Sales"].quantile(0.66)
    df["Performance_Label"] = pd.cut(
        df["Sales"],
        bins=[-np.inf, q33, q66, np.inf],
        labels=["Low", "Medium", "High"]
    )

    return df


def prepare_features_target(
    df: pd.DataFrame,
    target: str = "Sales",
    features: list = None,
    include_engineered: bool = False
):
    """
    Sépare features et cible.
    Par défaut utilise TV, Radio, Social Media, Influencer.
    """
    if features is None:
        features = ["TV", "Radio", "Social Media", "Influencer"]
        if include_engineered:
            features += ["Total_Budget", "TV_Share", "Radio_Share", "Social_Share"]

    X = df[features].copy()
    y = df[target].copy()
    return X, y


def build_preprocessor(numerical_features: list, categorical_features: list):
    """
    Construit un ColumnTransformer pour le preprocessing :
    - StandardScaler sur les features numériques
    - OneHotEncoder sur les features catégorielles
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_features),
            ("cat", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), categorical_features),
        ],
        remainder="passthrough"
    )
    return preprocessor


def split_data(X, y, test_size=0.2, random_state=42):
    """Split train/test stratifié pour la reproductibilité."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def get_feature_names(preprocessor, numerical_features, categorical_features):
    """Récupère les noms de features après transformation."""
    cat_encoder = preprocessor.named_transformers_["cat"]
    cat_names = cat_encoder.get_feature_names_out(categorical_features).tolist()
    return numerical_features + cat_names


def save_preprocessor(preprocessor, path: str):
    """Sauvegarde le preprocessor."""
    joblib.dump(preprocessor, path)


def load_preprocessor(path: str):
    """Charge le preprocessor."""
    return joblib.load(path)
