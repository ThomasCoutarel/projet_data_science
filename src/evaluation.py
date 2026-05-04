"""
Module d'évaluation et de comparaison des modèles.
Fournit des métriques, visualisations et analyses d'erreurs.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.model_selection import cross_val_score


def regression_metrics(y_true, y_pred, model_name="Model"):
    """Calcule les métriques de régression."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

    return {
        "Model": model_name,
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R²": round(r2, 4),
        "MAPE (%)": round(mape, 2),
    }


def classification_metrics(y_true, y_pred, model_name="Model"):
    """Calcule les métriques de classification."""
    return {
        "Model": model_name,
        "Accuracy": round(accuracy_score(y_true, y_pred), 4),
        "Precision (macro)": round(precision_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "Recall (macro)": round(recall_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "F1-Score (macro)": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
    }


def compare_models(results_list: list) -> pd.DataFrame:
    """Crée un tableau comparatif des modèles."""
    return pd.DataFrame(results_list)


def plot_predictions_vs_actual(y_true, y_pred, model_name="Model", ax=None):
    """Scatter plot Prédictions vs Valeurs réelles."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 5))

    ax.scatter(y_true, y_pred, alpha=0.4, s=15, color="#4C72B0")
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], "r--", lw=2, label="Idéal")
    ax.set_xlabel("Valeurs Réelles")
    ax.set_ylabel("Prédictions")
    ax.set_title(f"{model_name} - Prédictions vs Réel")
    ax.legend()
    return ax


def plot_residuals(y_true, y_pred, model_name="Model", ax=None):
    """Distribution des résidus."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 5))

    residuals = y_true - y_pred
    ax.hist(residuals, bins=40, color="#4C72B0", edgecolor="white", alpha=0.8)
    ax.axvline(0, color="red", linestyle="--", lw=2)
    ax.set_xlabel("Résidus")
    ax.set_ylabel("Fréquence")
    ax.set_title(f"{model_name} - Distribution des Résidus")
    return ax


def plot_model_comparison(comparison_df: pd.DataFrame, metric: str = "R²"):
    """Bar plot comparatif des modèles sur une métrique."""
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B3", "#CCB974"]
    bars = ax.bar(
        comparison_df["Model"], comparison_df[metric],
        color=colors[:len(comparison_df)], edgecolor="white"
    )
    ax.set_ylabel(metric)
    ax.set_title(f"Comparaison des Modèles - {metric}")

    for bar, val in zip(bars, comparison_df[metric]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{val:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    plt.xticks(rotation=15)
    plt.tight_layout()
    return fig


def plot_feature_importance(importances, feature_names, model_name="Model", top_n=15):
    """Bar plot de l'importance des features."""
    indices = np.argsort(importances)[::-1][:top_n]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(
        range(len(indices)),
        importances[indices][::-1],
        color="#4C72B0", edgecolor="white"
    )
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] for i in indices[::-1]])
    ax.set_xlabel("Importance")
    ax.set_title(f"{model_name} - Feature Importance (Top {top_n})")
    plt.tight_layout()
    return fig


def cross_validate_model(model, X, y, cv=5, scoring="r2"):
    """Effectue une validation croisée."""
    scores = cross_val_score(model, X, y, cv=cv, scoring=scoring)
    return {
        "mean": round(scores.mean(), 4),
        "std": round(scores.std(), 4),
        "scores": scores
    }
