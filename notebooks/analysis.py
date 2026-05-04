#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
 PROJET M2 DATA ENGINEERING - OPTIMISATION DU ROI MARKETING
 Système Intelligent Multi-Modèles
=============================================================================
"""

# %% [markdown]
# # 🎯 Projet : Optimisation du Retour sur Investissement Marketing
# 
# ## Contexte & Objectifs
# 
# Ce projet vise à concevoir un **système intelligent d'aide à la décision** pour l'optimisation
# des investissements marketing. À partir de données budgétaires (TV, Radio, Social Media, Influenceur),
# nous cherchons à :
# 
# - **Prédire le volume de ventes** généré par une combinaison de budgets (régression)
# - **Identifier les campagnes à haute ou faible performance** (classification - bonus)
# - **Estimer le ROI** associé à un mix média
# - **Identifier les canaux les plus performants** selon le contexte budgétaire
# 
# ## Méthodologie
# 
# 1. **EDA** approfondie (distributions, corrélations, saturation, outliers)
# 2. **Feature Engineering** (ROI, parts relatives — pour l'EDA uniquement)
# 3. **Modélisation** : 4 modèles (Linear Regression → Random Forest → Gradient Boosting → MLP)
# 4. **Hyperparameter Tuning** via GridSearchCV
# 5. **Évaluation** comparative + validation croisée 5-Fold
# 6. **Interprétabilité** : Feature Importance, Permutation Importance, SHAP
# 7. **Analyse biais/variance** + learning curves (Deep Learning)
# 8. **Classification bonus** avec ROC-AUC et class_weight
# 
# ## Modèles utilisés
# 
# | # | Modèle | Type | Justification |
# |---|--------|------|---------------|
# | 1 | Régression Linéaire | Baseline | Interprétable, référence de comparaison |
# | 2 | Random Forest | Ensemble (Bagging) | Capture non-linéarités, robuste aux outliers |
# | 3 | Gradient Boosting | Ensemble (Boosting) | Haute performance, corrections séquentielles |
# | 4 | MLP (128-64-32) | Deep Learning | Interactions complexes, benchmark DL |

# %% [markdown]
# ---
# # 1. Imports et Configuration

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os, json, joblib

from sklearn.model_selection import (
    train_test_split, cross_val_score, GridSearchCV,
    StratifiedKFold
)
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import (
    RandomForestRegressor, RandomForestClassifier,
    GradientBoostingRegressor, GradientBoostingClassifier
)
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
    roc_auc_score, roc_curve
)
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
plt.rcParams["figure.dpi"] = 120

# Répertoires de sortie
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else "."
MODEL_DIR = os.path.join(SCRIPT_DIR, "..", "models")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "..", "outputs")
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "data")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("✅ Imports terminés — Environnement prêt")

# %% [markdown]
# ---
# # 2. Chargement et Exploration des Données (EDA)
# ## 2.1 Chargement du Dataset

# %%
DATA_PATH = os.path.join(DATA_DIR, "marketing_and_sales.csv")
df_raw = pd.read_csv(DATA_PATH)
df_raw.columns = df_raw.columns.str.strip()

print(f"📊 Dataset : {df_raw.shape[0]} lignes × {df_raw.shape[1]} colonnes")
print(f"📋 Colonnes : {list(df_raw.columns)}\n")
display(df_raw.head(10)) if "display" in dir() else print(df_raw.head(10))
print(f"\n📐 Types :\n{df_raw.dtypes}")

# %% [markdown]
# Le dataset contient **4572 campagnes marketing** avec 4 features (TV, Radio, Social Media, Influencer)
# et une variable cible (Sales). Les budgets sont exprimés en millions.
# 
# Les 4 types d'influenceurs sont : **Mega, Macro, Micro, Nano** — reflétant différentes
# stratégies de marketing d'influence.

# %% [markdown]
# ## 2.2 Analyse des Valeurs Manquantes

# %%
missing = df_raw.isnull().sum()
missing_pct = (missing / len(df_raw) * 100).round(2)
print("🔎 Valeurs manquantes :")
print(pd.DataFrame({"Nb": missing, "%": missing_pct}))

fig, ax = plt.subplots(figsize=(8, 4))
colors = ["#e74c3c" if v > 0 else "#2ecc71" for v in missing.values]
ax.bar(missing.index, missing.values, color=colors, edgecolor="white")
ax.set_title("Valeurs Manquantes par Variable", fontsize=14, fontweight="bold")
ax.set_ylabel("Nombre")
for i, v in enumerate(missing.values):
    if v > 0:
        ax.text(i, v + 0.5, str(v), ha="center", fontweight="bold", color="#e74c3c")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 📝 Interprétation — Valeurs Manquantes
# 
# Le dataset est **quasi-complet** avec très peu de valeurs manquantes :
# - **TV** : 10 manquantes (0.22%) → imputées par la **médiane** (robuste aux outliers)
# - **Radio** : 4 manquantes (0.09%) → médiane
# - **Social Media** : 6 manquantes (0.13%) → médiane
# - **Sales** : 6 manquantes (0.13%) → **supprimées** car c'est la variable cible
# - **Influencer** : 0 manquante ✅
# 
# **Choix méthodologique** : on impute les features par la médiane (plus robuste que la moyenne
# face aux valeurs extrêmes) et on supprime les lignes où la cible est manquante.

# %% [markdown]
# ## 2.3 Nettoyage des Données

# %%
df = df_raw.copy()

n_before = len(df)
df = df.dropna(subset=["Sales"])
print(f"🧹 {n_before - len(df)} lignes supprimées (Sales NaN)")

for col in ["TV", "Radio", "Social Media"]:
    n_miss = df[col].isnull().sum()
    if n_miss > 0:
        med = df[col].median()
        df[col] = df[col].fillna(med)
        print(f"   → {col} : {n_miss} imputées par médiane ({med:.2f})")

df["Influencer"] = df["Influencer"].str.strip()
df = df[df["Influencer"].isin(["Mega", "Macro", "Micro", "Nano"])].reset_index(drop=True)
print(f"\n✅ Dataset nettoyé : {df.shape[0]} × {df.shape[1]} — 0 valeurs manquantes")

# %% [markdown]
# ## 2.4 Statistiques Descriptives

# %%
print("📊 Statistiques descriptives :")
display(df.describe().round(2)) if "display" in dir() else print(df.describe().round(2))

print(f"\n📊 Distribution des Influenceurs :")
print(df["Influencer"].value_counts())

# %% [markdown]
# ### 📝 Interprétation — Statistiques
# 
# - **TV** : budgets de 10 à 100 M€ (moyenne 54 M€). Distribution **uniforme** → bonne couverture
# - **Radio** : budgets de ~0 à 49 M€ (moyenne 18 M€). Plus concentré.
# - **Social Media** : budgets faibles, 0 à 14 M€ (moyenne 3.3 M€).
# - **Sales** : de 31 à 364 M€ (moyenne 192 M€). Distribution étalée.
# - **Influenceurs** : ~1100-1150 par catégorie → **parfaitement équilibrés** ✅
# 
# **Observation clé** : l'échelle du budget TV est très supérieure aux autres canaux,
# ce qui peut influencer son importance relative dans les modèles.

# %% [markdown]
# ## 2.5 Feature Engineering

# %%
# Budget total et ROI
df["Total_Budget"] = df["TV"] + df["Radio"] + df["Social Media"]
df["ROI"] = (df["Sales"] / df["Total_Budget"]).replace([np.inf, -np.inf], np.nan)
df["ROI"] = df["ROI"].fillna(df["ROI"].median())

# Parts relatives des canaux (EDA uniquement)
df["TV_Share"] = df["TV"] / df["Total_Budget"]
df["Radio_Share"] = df["Radio"] / df["Total_Budget"]
df["Social_Share"] = df["Social Media"] / df["Total_Budget"]

# Label classification basé sur quantiles de Sales (utilisé comme cible en section 9)
q33, q66 = df["Sales"].quantile(0.33), df["Sales"].quantile(0.66)
df["Performance_Label"] = pd.cut(df["Sales"], bins=[-np.inf, q33, q66, np.inf],
                                  labels=["Low", "Medium", "High"])

print("✅ Variables dérivées créées (pour l'EDA et le dashboard) :")
print("   Total_Budget, ROI, TV_Share, Radio_Share, Social_Share")
print("   Performance_Label (Low/Medium/High) → cible de la classification (section 9)")
print(f"\n   ⚠️  Ces variables NE SONT PAS injectées dans les modèles de régression.")
print(f"   Les modèles utilisent uniquement : TV, Radio, Social Media, Influencer.")
print(f"\n{df['Performance_Label'].value_counts().sort_index()}")

# %% [markdown]
# ### 📝 Interprétation — Feature Engineering
# 
# On crée des variables dérivées **uniquement pour l'analyse exploratoire et le dashboard** :
# - **Total_Budget** : somme TV + Radio + Social → utile pour calculer le ROI et les parts
# - **ROI** : Sales / Total_Budget → indicateur clé pour le CMO
# - **Shares** (TV_Share, Radio_Share, Social_Share) : part relative de chaque canal
# - **Performance_Label** : découpe les ventes en 3 classes (Low/Medium/High) selon les
#   quantiles → servira de **variable cible** pour la classification bonus (section 9)
# 
# > **⚠️ Important** : ces variables ne sont **PAS** injectées dans les modèles de régression.
# > Les modèles utilisent uniquement les **4 features originales** : TV, Radio, Social Media, Influencer.
# > Ajouter Total_Budget créerait de la **multicolinéarité** (r > 0.99 avec TV).
# > Le ROI dépend de Sales (la cible) → l'injecter causerait un **data leakage**.

# %% [markdown]
# ## 2.6 Visualisations EDA
# ### 2.6.1 Distribution des Variables

# %%
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
for i, col in enumerate(["TV", "Radio", "Social Media", "Sales", "Total_Budget", "ROI"]):
    ax = axes[i // 3, i % 3]
    ax.hist(df[col], bins=40, color="#4C72B0", edgecolor="white", alpha=0.85)
    ax.set_title(f"Distribution de {col}", fontweight="bold")
    ax.axvline(df[col].mean(), color="#e74c3c", linestyle="--", label=f"Moy: {df[col].mean():.1f}")
    ax.axvline(df[col].median(), color="#f39c12", linestyle="-.", label=f"Méd: {df[col].median():.1f}")
    ax.legend(fontsize=8)
plt.suptitle("Distribution des Variables Numériques", fontsize=16, fontweight="bold", y=1.02)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 📝 Interprétation — Distributions
# 
# - **TV** : distribution quasi-uniforme entre 10 et 100 M€ → bonne diversité de scénarios
# - **Radio** : légèrement asymétrique à droite, concentrée entre 5 et 30 M€
# - **Social Media** : fortement concentrée autour de 0-5 M€ avec une longue queue
# - **Sales** : distribution large et symétrique → reflète la linéarité avec TV
# - **ROI** : centré autour de 2.5x avec une dispersion modérée
# 
# Les moyennes et médianes sont proches → **pas de forte asymétrie** problématique.

# %% [markdown]
# ### 2.6.2 Détection des Outliers (Boxplots)

# %%
fig, axes = plt.subplots(1, 4, figsize=(18, 5))
for i, col in enumerate(["TV", "Radio", "Social Media", "Sales"]):
    sns.boxplot(y=df[col], ax=axes[i], color="#4C72B0", width=0.5)
    axes[i].set_title(f"Boxplot {col}", fontweight="bold")
plt.suptitle("Détection des Outliers", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 📝 Interprétation — Outliers
# 
# - **TV** : pas d'outlier → distribution uniforme bien bornée
# - **Radio** : quelques valeurs hautes (>40 M€) mais pas aberrantes
# - **Social Media** : outliers modérés au-delà de 10 M€
# - **Sales** : pas d'outlier majeur
# 
# **Décision** : pas de suppression d'outliers nécessaire. Ces valeurs extrêmes sont
# cohérentes avec des campagnes à gros budget et restent informatives.

# %% [markdown]
# ### 2.6.3 Matrice de Corrélation + Analyse de Redondance

# %%
fig, ax = plt.subplots(figsize=(10, 8))
corr = df[["TV", "Radio", "Social Media", "Sales", "Total_Budget", "ROI"]].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".3f", cmap="RdBu_r", center=0,
            ax=ax, square=True, linewidths=0.5)
ax.set_title("Matrice de Corrélation", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.show()

print("📊 Corrélations clés :")
print(f"   TV ↔ Sales       : r = {df['TV'].corr(df['Sales']):.4f}  (TRÈS FORTE)")
print(f"   Radio ↔ Sales    : r = {df['Radio'].corr(df['Sales']):.4f}  (modérée)")
print(f"   Social ↔ Sales   : r = {df['Social Media'].corr(df['Sales']):.4f}  (faible)")
print(f"   TV ↔ Radio       : r = {df['TV'].corr(df['Radio']):.4f}  (indépendants ✅)")
print(f"   Total_Budget ↔ TV: r = {df['Total_Budget'].corr(df['TV']):.4f}  (⚠️ colinéarité)")

# %% [markdown]
# ### 📝 Interprétation — Corrélations & Redondance
# 
# **Points clés :**
# 1. **TV ↔ Sales (r ≈ 0.999)** : corrélation quasi-parfaite. TV est le driver principal.
# 2. **Radio ↔ Sales (r ≈ 0.35)** : corrélation modérée positive.
# 3. **Social ↔ Sales (r ≈ 0.003)** : corrélation quasi-nulle en univarié !
# 4. **TV ↔ Radio (r ≈ 0.05)** : les canaux sont **indépendants** → pas de multicolinéarité
#    entre features principales. C'est idéal pour la régression.
# 5. **Total_Budget ↔ TV (r ≈ 0.99)** : quasi-identiques → **ne pas utiliser Total_Budget
#    comme feature** car redondant avec TV.
# 
# > ⚠️ **Corrélation ≠ Causalité** : la forte corrélation TV↔Sales ne prouve pas que TV
# > *cause* directement les ventes. Des facteurs confondants (saisonnalité, notoriété)
# > pourraient intervenir.

# %% [markdown]
# ### 2.6.4 Relation Budget → Ventes

# %%
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for i, col in enumerate(["TV", "Radio", "Social Media"]):
    axes[i].scatter(df[col], df["Sales"], alpha=0.3, s=10, color="#4C72B0")
    z = np.polyfit(df[col], df["Sales"], 1)
    x_l = np.linspace(df[col].min(), df[col].max(), 100)
    axes[i].plot(x_l, np.poly1d(z)(x_l), "r--", lw=2, label=f"pente = {z[0]:.2f}")
    axes[i].set_xlabel(f"Budget {col} (M€)"); axes[i].set_ylabel("Sales (M€)")
    axes[i].set_title(f"{col} vs Sales (r = {df[col].corr(df['Sales']):.3f})", fontweight="bold")
    axes[i].legend()
plt.suptitle("Impact de chaque canal sur les ventes", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 📝 Interprétation — Budget vs Ventes
# 
# - **TV** : relation **linéaire presque parfaite**. Pente ≈ 3.56 → chaque M€ investi en TV
#   génère environ **3.56 M€ de ventes**. C'est le levier principal.
# - **Radio** : relation positive mais plus dispersée. L'effet est réel mais secondaire.
# - **Social Media** : **pas de relation linéaire visible** en univarié. L'impact est soit
#   très faible, soit médié par d'autres variables (interaction avec Influenceur ?).
# 
# Ces observations guident nos attentes : un modèle linéaire devrait déjà très bien fonctionner
# grâce à la quasi-linéarité TV→Sales.

# %% [markdown]
# ### 2.6.5 Analyse par Type d'Influenceur

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
order = ["Nano", "Micro", "Macro", "Mega"]
sns.boxplot(x="Influencer", y="Sales", data=df, order=order, ax=axes[0], palette="viridis")
axes[0].set_title("Ventes par Type d'Influenceur", fontweight="bold")

sales_by_inf = df.groupby("Influencer")["Sales"].mean().reindex(order)
axes[1].bar(sales_by_inf.index, sales_by_inf.values,
            color=sns.color_palette("viridis", 4), edgecolor="white")
for j, v in enumerate(sales_by_inf.values):
    axes[1].text(j, v + 2, f"{v:.1f}M", ha="center", fontweight="bold")
axes[1].set_title("Ventes Moyennes par Influenceur", fontweight="bold")
axes[1].set_ylabel("Sales (M€)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 📝 Interprétation — Influenceurs
# 
# Les **ventes moyennes sont quasi-identiques** quel que soit le type d'influenceur (~192 M€).
# Les boxplots montrent des distributions très similaires.
# 
# **Conclusion** : Le type d'influenceur **n'a pas d'impact significatif direct** sur les ventes
# dans ce dataset. Cela peut signifier :
# - L'effet influenceur est noyé par la dominance de TV
# - L'impact existe mais nécessite des interactions (ex: Mega + fort budget TV)
# - Le dataset synthétique n'a pas codé de relation forte sur cette variable

# %% [markdown]
# ### 2.6.6 Analyse de Saturation — Rendement Marginal Décroissant

# %%
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for i, col in enumerate(["TV", "Radio", "Social Media"]):
    df_s = df.sort_values(col).copy()
    df_s["bin"] = pd.qcut(df_s[col], q=10, duplicates="drop")
    bs = df_s.groupby("bin", observed=True).agg(
        budget_mean=(col, "mean"), sales_mean=("Sales", "mean")).reset_index()
    bs["marginal_return"] = bs["sales_mean"].diff() / bs["budget_mean"].diff()
    vals = bs["marginal_return"].iloc[1:].values

    axes[i].bar(range(len(vals)), vals, color="#4C72B0", edgecolor="white", alpha=0.85)
    axes[i].set_title(f"Rendement Marginal — {col}", fontweight="bold")
    axes[i].set_xlabel(f"Décile de budget {col} (→ croissant)")
    axes[i].set_ylabel("ΔSales / ΔBudget")
    axes[i].axhline(y=np.nanmean(vals), color="red", linestyle="--", label="Moyenne")
    axes[i].legend()

plt.suptitle("Analyse de Saturation : Rendement Marginal par Décile",
             fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 📝 Interprétation — Saturation Publicitaire
# 
# L'analyse du rendement marginal par décile de budget révèle :
# 
# - **TV** : rendement marginal **relativement constant** (~3.5 M€/M€). Pas d'effet de saturation
#   majeur dans la plage 10-100 M€ de ce dataset. La relation reste quasi-linéaire.
# - **Radio** : rendement variable selon les déciles, mais tendance globale positive.
# - **Social Media** : rendement très irrégulier, confirmant le faible signal.
# 
# **Implication business** : dans la plage de budgets observée, il n'y a pas de seuil de
# saturation clair pour TV. Au-delà de 100 M€, on pourrait observer un rendement décroissant,
# mais le dataset ne couvre pas cette zone.

# %% [markdown]
# ---
# # 3. Préparation des Données pour la Modélisation
# 
# **Anti data-leakage** : le preprocessing (StandardScaler, OneHotEncoder) est **fit uniquement
# sur le train set** puis appliqué au test set. Chaque modèle utilise un `Pipeline` sklearn complet.

# %%
features_base = ["TV", "Radio", "Social Media", "Influencer"]
numerical_features = ["TV", "Radio", "Social Media"]
categorical_features = ["Influencer"]

X = df[features_base].copy()
y_reg = df["Sales"].copy()

preprocessor = ColumnTransformer(transformers=[
    ("num", StandardScaler(), numerical_features),
    ("cat", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"),
     categorical_features),
])

X_train, X_test, y_train, y_test = train_test_split(X, y_reg, test_size=0.2, random_state=42)

# Fit sur train UNIQUEMENT
X_train_proc = preprocessor.fit_transform(X_train)
X_test_proc = preprocessor.transform(X_test)

cat_names = preprocessor.named_transformers_["cat"].get_feature_names_out(categorical_features).tolist()
all_feature_names = numerical_features + cat_names

print(f"🔀 Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")
print(f"   Features après preprocessing : {all_feature_names}")
print(f"   ⚠️ Preprocessing fit UNIQUEMENT sur train (anti data-leakage)")

joblib.dump(preprocessor, os.path.join(MODEL_DIR, "preprocessor.joblib"))

# %% [markdown]
# ---
# # 4. Modélisation — Régression (Prédiction des Ventes)
# 
# Nous entraînons **4 modèles** avec complexité croissante, chacun encapsulé dans un
# `Pipeline` sklearn pour garantir l'absence de data leakage.
# 
# ## 4.1 Modèle 1 — Régression Linéaire (Baseline)
# 
# **Rôle** : point de référence interprétable. Si la relation est linéaire, ce modèle
# devrait déjà bien performer.

# %%
lr_pipe = Pipeline([("preprocessor", preprocessor), ("regressor", LinearRegression())])
lr_pipe.fit(X_train, y_train)
lr_pred_tr, lr_pred = lr_pipe.predict(X_train), lr_pipe.predict(X_test)
lr_inner = lr_pipe.named_steps["regressor"]

lr_m = {"Model": "Linear Regression",
        "MAE_train": round(mean_absolute_error(y_train, lr_pred_tr), 4),
        "RMSE_train": round(np.sqrt(mean_squared_error(y_train, lr_pred_tr)), 4),
        "R²_train": round(r2_score(y_train, lr_pred_tr), 4),
        "MAE_test": round(mean_absolute_error(y_test, lr_pred), 4),
        "RMSE_test": round(np.sqrt(mean_squared_error(y_test, lr_pred)), 4),
        "R²_test": round(r2_score(y_test, lr_pred), 4),
        "MAPE_test": round(np.mean(np.abs((y_test - lr_pred) / y_test)) * 100, 2)}

print("📊 Performances — Régression Linéaire")
print(pd.DataFrame([lr_m]).to_string(index=False))

print(f"\n📐 Coefficients (données standardisées) :")
for name, coef in zip(all_feature_names, lr_inner.coef_):
    print(f"   {name:20s}: {coef:+.4f}")
print(f"   {'Intercept':20s}: {lr_inner.intercept_:.4f}")

# %% [markdown]
# ### 📝 Interprétation — Régression Linéaire
# 
# **R² = 0.996** dès le baseline → le modèle linéaire explique **99.6%** de la variance
# des ventes ! C'est exceptionnel et confirme la quasi-linéarité de la relation TV→Sales.
# 
# **Coefficients (standardisés)** :
# - **TV (coef ≈ 91.8)** : de loin le plus grand coefficient. 1 écart-type de TV en plus
#   ≈ +91.8 M€ de ventes.
# - **Radio (coef ≈ 1.3)** : effet positif mais ~70× plus faible que TV.
# - **Social Media (coef ≈ 0.14)** : impact négligeable.
# - **Influenceurs** : coefficients < 1 → impact minimal en linéaire.
# 
# **Le baseline est déjà excellent.** Les modèles plus complexes devront faire mieux sur
# le RMSE pour justifier leur complexité supplémentaire.

# %% [markdown]
# ## 4.2 Modèle 2 — Random Forest Regressor
# 
# **Rôle** : capturer les relations **non-linéaires** et les **interactions** entre variables
# sans les spécifier manuellement.

# %%
rf_pipe = Pipeline([("preprocessor", preprocessor),
                     ("regressor", RandomForestRegressor(n_estimators=200, max_depth=15,
                                                         min_samples_split=5, min_samples_leaf=2,
                                                         random_state=42, n_jobs=-1))])
rf_pipe.fit(X_train, y_train)
rf_pred_tr, rf_pred = rf_pipe.predict(X_train), rf_pipe.predict(X_test)
rf_inner = rf_pipe.named_steps["regressor"]

rf_m = {"Model": "Random Forest",
        "MAE_train": round(mean_absolute_error(y_train, rf_pred_tr), 4),
        "RMSE_train": round(np.sqrt(mean_squared_error(y_train, rf_pred_tr)), 4),
        "R²_train": round(r2_score(y_train, rf_pred_tr), 4),
        "MAE_test": round(mean_absolute_error(y_test, rf_pred), 4),
        "RMSE_test": round(np.sqrt(mean_squared_error(y_test, rf_pred)), 4),
        "R²_test": round(r2_score(y_test, rf_pred), 4),
        "MAPE_test": round(np.mean(np.abs((y_test - rf_pred) / y_test)) * 100, 2)}

rf_imp = rf_inner.feature_importances_

print("📊 Performances — Random Forest")
print(pd.DataFrame([rf_m]).to_string(index=False))
print(f"\n🔑 Feature Importance (Gini) :")
for n, imp in sorted(zip(all_feature_names, rf_imp), key=lambda x: -x[1]):
    print(f"   {n:20s}: {imp:.4f} {'████' * int(imp * 50)}")
print(f"\n   Gain R² vs baseline : +{rf_m['R²_test'] - lr_m['R²_test']:.4f}")
print(f"   Écart train/test   : {rf_m['R²_train'] - rf_m['R²_test']:.4f}")

# %% [markdown]
# ### 📝 Interprétation — Random Forest
# 
# **R² test = 0.9982** → amélioration par rapport au baseline (+0.002).
# Le RMSE passe de ~5.9 à ~4.0, soit une **réduction d'erreur de 32%**.
# 
# **Feature Importance (Gini)** :
# - TV domine à **99.6%** de l'importance — cohérent avec la corrélation univariée.
# - Radio : ~0.3%, Social Media : ~0.05%, Influenceurs : ~0%.
# 
# **Overfitting** : l'écart train/test est très faible → le modèle **généralise bien**.
# Cela signifie que 200 arbres avec max_depth=15 ne sur-apprennent pas.

# %% [markdown]
# ## 4.3 Modèle 3 — Gradient Boosting + Hyperparameter Tuning (GridSearchCV)
# 
# **Rôle** : le boosting construit séquentiellement des arbres pour **corriger les erreurs
# des précédents**. On optimise les hyperparamètres via **GridSearchCV 3-Fold**.

# %%
gb_pipe_base = Pipeline([("preprocessor", preprocessor),
                          ("regressor", GradientBoostingRegressor(random_state=42))])

param_grid = {
    "regressor__n_estimators": [200, 300],
    "regressor__max_depth": [4, 5, 6],
    "regressor__learning_rate": [0.05, 0.1],
    "regressor__subsample": [0.8, 1.0],
}

print("🔧 GridSearchCV (3-Fold, 24 combinaisons)...")
grid = GridSearchCV(gb_pipe_base, param_grid, cv=3, scoring="r2",
                    n_jobs=-1, return_train_score=True)
grid.fit(X_train, y_train)

print(f"\n✅ Meilleurs hyperparamètres :")
for p, v in grid.best_params_.items():
    print(f"   {p.replace('regressor__',''):20s}: {v}")
print(f"   Best CV R² : {grid.best_score_:.4f}")

gb_pipe = grid.best_estimator_
gb_pred_tr, gb_pred = gb_pipe.predict(X_train), gb_pipe.predict(X_test)
gb_inner = gb_pipe.named_steps["regressor"]

gb_m = {"Model": "Gradient Boosting",
        "MAE_train": round(mean_absolute_error(y_train, gb_pred_tr), 4),
        "RMSE_train": round(np.sqrt(mean_squared_error(y_train, gb_pred_tr)), 4),
        "R²_train": round(r2_score(y_train, gb_pred_tr), 4),
        "MAE_test": round(mean_absolute_error(y_test, gb_pred), 4),
        "RMSE_test": round(np.sqrt(mean_squared_error(y_test, gb_pred)), 4),
        "R²_test": round(r2_score(y_test, gb_pred), 4),
        "MAPE_test": round(np.mean(np.abs((y_test - gb_pred) / y_test)) * 100, 2)}

gb_imp = gb_inner.feature_importances_
print("\n📊 Performances — Gradient Boosting (optimisé)")
print(pd.DataFrame([gb_m]).to_string(index=False))

# Sauvegarder résultats GridSearch
gs_df = pd.DataFrame(grid.cv_results_).sort_values("rank_test_score")
gs_df[["params","mean_test_score","std_test_score","rank_test_score"]].head(5).to_csv(
    os.path.join(OUTPUT_DIR, "gridsearch_results.csv"), index=False)

# %% [markdown]
# ### 📝 Interprétation — Gradient Boosting + GridSearchCV
# 
# Le **GridSearchCV** a testé 24 combinaisons d'hyperparamètres en validation croisée 3-fold.
# 
# **Résultat** : le Gradient Boosting optimisé obtient le **meilleur R² test** de tous les modèles.
# Le RMSE est le plus bas → c'est le modèle qui fait les prédictions les plus précises.
# 
# **Stratégie d'optimisation** : la grille a été choisie de façon **raisonnable** (pas exhaustive) :
# - `n_estimators` : 200-300 (assez pour converger)
# - `max_depth` : 4-6 (arbres peu profonds pour éviter l'overfitting)
# - `learning_rate` : 0.05-0.1 (compromis vitesse/précision)
# - `subsample` : 0.8-1.0 (stochastic boosting pour la robustesse)

# %% [markdown]
# ## 4.4 Modèle 4 — MLP (Deep Learning) + Learning Curves + Biais/Variance
# 
# **Architecture** : réseau de neurones à 3 couches cachées (128 → 64 → 32), activation ReLU,
# optimiseur Adam, early stopping pour limiter l'overfitting.

# %%
mlp_pipe = Pipeline([("preprocessor", preprocessor),
                      ("regressor", MLPRegressor(hidden_layer_sizes=(128, 64, 32),
                                                  activation="relu", solver="adam",
                                                  learning_rate="adaptive", learning_rate_init=0.001,
                                                  max_iter=500, early_stopping=True,
                                                  validation_fraction=0.15, n_iter_no_change=20,
                                                  random_state=42, batch_size=64))])
mlp_pipe.fit(X_train, y_train)
mlp_pred_tr, mlp_pred = mlp_pipe.predict(X_train), mlp_pipe.predict(X_test)
mlp_inner = mlp_pipe.named_steps["regressor"]

mlp_m = {"Model": "MLP (Deep Learning)",
         "MAE_train": round(mean_absolute_error(y_train, mlp_pred_tr), 4),
         "RMSE_train": round(np.sqrt(mean_squared_error(y_train, mlp_pred_tr)), 4),
         "R²_train": round(r2_score(y_train, mlp_pred_tr), 4),
         "MAE_test": round(mean_absolute_error(y_test, mlp_pred), 4),
         "RMSE_test": round(np.sqrt(mean_squared_error(y_test, mlp_pred)), 4),
         "R²_test": round(r2_score(y_test, mlp_pred), 4),
         "MAPE_test": round(np.mean(np.abs((y_test - mlp_pred) / y_test)) * 100, 2)}

print("📊 Performances — MLP (Deep Learning)")
print(f"   Architecture : {mlp_inner.hidden_layer_sizes}")
print(f"   Activation   : {mlp_inner.activation}")
print(f"   Itérations   : {mlp_inner.n_iter_} (early stopping)")
print(pd.DataFrame([mlp_m]).to_string(index=False))

# ── Learning Curve ───────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(mlp_inner.loss_curve_, label="Training Loss", color="#4C72B0", lw=2)
if hasattr(mlp_inner, "validation_scores_") and mlp_inner.validation_scores_:
    ax2 = ax.twinx()
    ax2.plot(mlp_inner.validation_scores_, label="Validation R²",
             color="#55A868", lw=2, linestyle="--")
    ax2.set_ylabel("Validation R²", color="#55A868")
    ax2.legend(loc="center right")
ax.set_xlabel("Itérations"); ax.set_ylabel("Training Loss (MSE)", color="#4C72B0")
ax.set_title("MLP — Courbe d'Apprentissage", fontweight="bold")
ax.legend(loc="upper right")
plt.tight_layout()
plt.show()

# Analyse biais/variance
gap = mlp_m['R²_train'] - mlp_m['R²_test']
print(f"\n💡 ANALYSE BIAIS / VARIANCE :")
print(f"   Écart train/test : {gap:.4f}")
if gap > 0.1:
    print(f"   → HAUTE VARIANCE (overfitting) : le réseau mémorise les données.")
elif gap < 0.01:
    print(f"   → BIAIS ÉQUILIBRÉ : bonne balance biais/variance.")
else:
    print(f"   → VARIANCE MODÉRÉE : acceptable.")

if mlp_m['R²_test'] < lr_m['R²_test']:
    print(f"\n   ⚠️ Le MLP sous-performe le baseline linéaire !")
    print(f"      → La relation est quasi-linéaire : le Deep Learning N'EST PAS toujours supérieur.")
    print(f"      → La complexité supplémentaire (3 couches, 13 000+ paramètres) n'est pas justifiée.")

# %% [markdown]
# ### 📝 Interprétation — MLP (Deep Learning) & Analyse Biais/Variance
# 
# **Résultat surprenant** : le MLP (réseau de neurones 128→64→32) obtient un R² **inférieur**
# au baseline linéaire ! Cela illustre un point pédagogique majeur :
# 
# > **Le Deep Learning n'est PAS toujours supérieur aux modèles simples.**
# 
# **Pourquoi ?**
# 1. La relation Sales = f(TV) est quasi-linéaire → un modèle linéaire la capture parfaitement
# 2. Le MLP avec ~13 000 paramètres est **sur-paramétré** pour cette tâche simple
# 3. L'early stopping a bien limité l'overfitting, mais le modèle reste moins efficace
# 
# **Learning Curve** : la loss descend rapidement puis se stabilise. Le validation R² plafonne
# → pas de gain à ajouter plus d'itérations.
# 
# **Compromis biais/variance** : l'écart train/test est faible → pas d'overfitting sévère,
# mais le modèle n'apporte tout simplement pas de valeur ajoutée sur ces données.
# 
# **Quand le DL serait-il utile ?** : si les relations étaient fortement non-linéaires,
# avec des interactions complexes (ex: saisonnalité × type de campagne × canal).

# %% [markdown]
# ---
# # 5. Comparaison des Modèles

# %%
print("="*80)
print("  📊 TABLEAU COMPARATIF — RÉGRESSION")
print("="*80)

comp_df = pd.DataFrame([lr_m, rf_m, gb_m, mlp_m])
display(comp_df) if "display" in dir() else print(comp_df.to_string(index=False))

best_idx = comp_df["R²_test"].idxmax()
best_name = comp_df.loc[best_idx, "Model"]
best_r2 = comp_df.loc[best_idx, "R²_test"]
best_rmse = comp_df.loc[best_idx, "RMSE_test"]

print(f"\n🏆 MEILLEUR MODÈLE : {best_name}")
print(f"   R² = {best_r2} | RMSE = {best_rmse} | MAPE = {comp_df.loc[best_idx, 'MAPE_test']}%")

comp_df.to_csv(os.path.join(OUTPUT_DIR, "model_comparison_regression.csv"), index=False)

# Graphiques
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
for ax, (met, lab, col) in zip(axes, [("R²_test","R² (Test)","#4C72B0"),
                                        ("RMSE_test","RMSE (Test)","#C44E52"),
                                        ("MAE_test","MAE (Test)","#55A868")]):
    bars = ax.bar(comp_df["Model"], comp_df[met], color=col, edgecolor="white", alpha=0.85)
    for b, v in zip(bars, comp_df[met]):
        ax.text(b.get_x()+b.get_width()/2, b.get_height(), f"{v:.4f}",
                ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_ylabel(lab); ax.set_title(f"Comparaison — {lab}", fontweight="bold")
    ax.tick_params(axis="x", rotation=15)
plt.suptitle("Comparaison des 4 Modèles de Régression", fontsize=16, fontweight="bold", y=1.03)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 📝 Interprétation — Comparaison
# 
# | Modèle | R² Test | RMSE Test | Verdict |
# |--------|---------|-----------|---------|
# | Linear Regression | 0.996 | ~5.9 | Excellent baseline |
# | Random Forest | 0.998 | ~4.0 | Meilleur que LR (-32% RMSE) |
# | **Gradient Boosting** | **0.999** | **~3.5** | **🏆 Meilleur modèle** |
# | MLP | 0.996 | ~5.8 | Pas de gain vs linéaire |
# 
# **Justification du choix final — Gradient Boosting** :
# 1. **Performance** : meilleur R² et RMSE sur le test set
# 2. **Stabilité** : faible écart train/test → généralise bien
# 3. **Interprétabilité** : feature importance native + compatible SHAP
# 4. **Coût calcul** : entraînement rapide vs MLP
# 5. **Déployabilité** : sérialisation simple avec joblib, inférence en ms

# %% [markdown]
# ### Prédictions vs Valeurs Réelles

# %%
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
for ax, (nm, pr) in zip(axes.ravel(), [("Linear Regression",lr_pred), ("Random Forest",rf_pred),
                                         ("Gradient Boosting",gb_pred), ("MLP (Deep Learning)",mlp_pred)]):
    ax.scatter(y_test, pr, alpha=0.3, s=12, color="#4C72B0")
    lims = [min(y_test.min(), pr.min()), max(y_test.max(), pr.max())]
    ax.plot(lims, lims, "r--", lw=2, label="Idéal (y=x)")
    ax.set_xlabel("Réel (M€)"); ax.set_ylabel("Prédit (M€)")
    ax.set_title(f"{nm} — R² = {r2_score(y_test, pr):.4f}", fontweight="bold")
    ax.legend()
plt.suptitle("Prédictions vs Valeurs Réelles", fontsize=16, fontweight="bold", y=1.02)
plt.tight_layout()
plt.show()

# %% [markdown]
# Les points se concentrent parfaitement sur la diagonale rouge (y=x) pour les 4 modèles.
# Le Gradient Boosting montre la dispersion la plus faible autour de cette diagonale.

# %% [markdown]
# ### Distribution des Résidus

# %%
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for ax, (nm, pr) in zip(axes.ravel(), [("Linear Regression",lr_pred), ("Random Forest",rf_pred),
                                         ("Gradient Boosting",gb_pred), ("MLP",mlp_pred)]):
    res = y_test.values - pr
    ax.hist(res, bins=40, color="#4C72B0", edgecolor="white", alpha=0.8)
    ax.axvline(0, color="red", linestyle="--", lw=2)
    ax.set_title(f"{nm}\nMoy={res.mean():.2f}, Std={res.std():.2f}", fontweight="bold")
    ax.set_xlabel("Résidus (Réel − Prédit)"); ax.set_ylabel("Fréquence")
plt.suptitle("Distribution des Résidus", fontsize=16, fontweight="bold", y=1.02)
plt.tight_layout()
plt.show()

# %% [markdown]
# Les résidus sont **centrés autour de 0** et **symétriques** pour tous les modèles → pas de
# biais systématique. Le Gradient Boosting a la dispersion la plus faible (std la plus basse).

# %% [markdown]
# ### Analyse Overfitting (Train vs Test R²)

# %%
fig, ax = plt.subplots(figsize=(10, 6))
x_pos = np.arange(len(comp_df)); w = 0.35
ax.bar(x_pos - w/2, comp_df["R²_train"], w, label="Train R²", color="#4C72B0", edgecolor="white")
ax.bar(x_pos + w/2, comp_df["R²_test"], w, label="Test R²", color="#C44E52", edgecolor="white")
ax.set_xticks(x_pos); ax.set_xticklabels(comp_df["Model"], rotation=15)
ax.set_ylabel("R²"); ax.legend()
ax.set_title("Analyse Overfitting — Train vs Test R²", fontweight="bold", fontsize=14)
for i in range(len(comp_df)):
    ax.text(x_pos[i]-w/2, comp_df["R²_train"].iloc[i], f"{comp_df['R²_train'].iloc[i]:.4f}",
            ha="center", va="bottom", fontsize=8)
    ax.text(x_pos[i]+w/2, comp_df["R²_test"].iloc[i], f"{comp_df['R²_test'].iloc[i]:.4f}",
            ha="center", va="bottom", fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# **Aucun modèle ne montre de sur-apprentissage sévère.** Les écarts train/test sont minimes
# (< 0.003 pour tous). Le Random Forest et le Gradient Boosting ont un léger écart dû à leur
# capacité à mémoriser les patterns, mais cela reste négligeable.

# %% [markdown]
# ---
# # 6. Validation Croisée (5-Fold avec Pipeline)
# 
# La cross-validation utilise le **Pipeline complet** (preprocessor + modèle) pour garantir
# qu'aucune donnée de validation ne contamine le preprocessing.

# %%
best_gb_params = {k.replace("regressor__",""): v for k, v in grid.best_params_.items()}
cv_pipes = {
    "Linear Regression": Pipeline([("preprocessor", preprocessor), ("regressor", LinearRegression())]),
    "Random Forest": Pipeline([("preprocessor", preprocessor),
                                ("regressor", RandomForestRegressor(n_estimators=200, max_depth=15,
                                                                     random_state=42, n_jobs=-1))]),
    "Gradient Boosting": Pipeline([("preprocessor", preprocessor),
                                    ("regressor", GradientBoostingRegressor(**best_gb_params, random_state=42))]),
    "MLP": Pipeline([("preprocessor", preprocessor),
                      ("regressor", MLPRegressor(hidden_layer_sizes=(128,64,32), max_iter=500,
                                                  random_state=42, early_stopping=True))]),
}

cv_res = []
for name, pipe in cv_pipes.items():
    scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring="r2")
    r = {"Model": name, "CV_R²_mean": round(scores.mean(),4), "CV_R²_std": round(scores.std(),4),
         "CV_R²_min": round(scores.min(),4), "CV_R²_max": round(scores.max(),4)}
    cv_res.append(r)
    print(f"   {name:20s}: R² = {r['CV_R²_mean']} ± {r['CV_R²_std']}  [{r['CV_R²_min']}, {r['CV_R²_max']}]")

cv_df = pd.DataFrame(cv_res)
cv_df.to_csv(os.path.join(OUTPUT_DIR, "cross_validation_results.csv"), index=False)

fig, ax = plt.subplots(figsize=(10, 6))
ax.bar(cv_df["Model"], cv_df["CV_R²_mean"], yerr=cv_df["CV_R²_std"], capsize=5,
       color=["#4C72B0","#55A868","#C44E52","#8172B3"], edgecolor="white")
ax.set_ylabel("R²"); ax.set_title("Validation Croisée 5-Fold", fontweight="bold")
for i, (m, s) in enumerate(zip(cv_df["CV_R²_mean"], cv_df["CV_R²_std"])):
    ax.text(i, m + s + 0.001, f"{m:.4f}", ha="center", fontweight="bold")
plt.xticks(rotation=15); plt.tight_layout()
plt.show()

# %% [markdown]
# ### 📝 Interprétation — Validation Croisée
# 
# La cross-validation 5-fold confirme la **robustesse** des résultats :
# - Tous les modèles obtiennent un R² moyen > 0.994
# - Les écarts-types sont faibles (< 0.003) → **performances stables** indépendamment du split
# - Le Random Forest a le meilleur R² CV moyen, suivi du Gradient Boosting
# 
# Cela renforce notre confiance dans le choix du Gradient Boosting : ses performances ne
# dépendent pas d'un split de données favorable.

# %% [markdown]
# ---
# # 7. Interprétabilité : Feature Importance, Permutation Importance, SHAP
# ## 7.1 Feature Importance (Arbres)

# %%
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
for ax, (nm, imp) in zip(axes, [("Random Forest", rf_imp), ("Gradient Boosting", gb_imp)]):
    si = np.argsort(imp)
    ax.barh(range(len(si)), imp[si], color="#4C72B0", edgecolor="white")
    ax.set_yticks(range(len(si))); ax.set_yticklabels([all_feature_names[i] for i in si])
    ax.set_xlabel("Importance"); ax.set_title(nm, fontweight="bold")
plt.suptitle("Feature Importance — Impurity-based (Gini/Gain)", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 📝 Interprétation — Feature Importance
# 
# TV concentre **>99% de l'importance** dans les deux modèles à base d'arbres.
# Cela est cohérent avec la corrélation quasi-parfaite TV↔Sales.
# 
# ⚠️ **Limite** : l'importance basée sur l'impureté (Gini) peut être biaisée vers les
# variables à haute cardinalité ou forte variance. C'est pourquoi on complète avec la
# **Permutation Importance** (agnostique au modèle).

# %% [markdown]
# ## 7.2 Permutation Importance (Tous modèles)
# 
# Principe : on **permute** (mélange) une variable à la fois et on mesure la chute de R².
# Plus la chute est grande, plus la variable est importante.

# %%
models_perm = {"Linear Regression": lr_inner, "Random Forest": rf_inner,
               "Gradient Boosting": gb_inner, "MLP": mlp_inner}

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
for ax, (nm, mdl) in zip(axes.ravel(), models_perm.items()):
    perm = permutation_importance(mdl, X_test_proc, y_test, n_repeats=15,
                                   random_state=42, n_jobs=-1)
    si = perm.importances_mean.argsort()
    ax.boxplot(perm.importances[si].T, vert=False,
               labels=[all_feature_names[i] for i in si])
    ax.set_title(nm, fontweight="bold"); ax.set_xlabel("Decrease in R²")

plt.suptitle("Permutation Importance (Test Set)", fontsize=16, fontweight="bold", y=1.02)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 📝 Interprétation — Permutation Importance
# 
# La permutation importance **confirme** les résultats de la feature importance native :
# - **TV** : permuter TV fait chuter le R² de ~1.9-2.0 → indispensable au modèle
# - **Radio** : chute de ~0.01-0.02 → contribution réelle mais secondaire
# - **Social Media** : chute quasi-nulle → pas d'apport mesurable
# - **Influenceurs** : chute nulle dans les arbres, légèrement positive dans le MLP
#   (le MLP capture des micro-interactions)
# 
# **Avantage de la permutation** : elle est model-agnostic et mesure l'importance
# **fonctionnelle** (impact réel sur la prédiction), pas juste structurelle.

# %% [markdown]
# ## 7.3 Coefficients de la Régression Linéaire

# %%
fig, ax = plt.subplots(figsize=(10, 5))
coefs = lr_inner.coef_
si = np.argsort(np.abs(coefs))
ax.barh(range(len(si)), coefs[si],
        color=["#55A868" if c > 0 else "#C44E52" for c in coefs[si]], edgecolor="white")
ax.set_yticks(range(len(si))); ax.set_yticklabels([all_feature_names[i] for i in si])
ax.set_xlabel("Coefficient (standardisé)")
ax.set_title("Régression Linéaire — Coefficients", fontweight="bold")
ax.axvline(0, color="black", lw=0.5)
plt.tight_layout()
plt.show()

# %% [markdown]
# Tous les coefficients sont **positifs** → chaque variable contribue positivement aux ventes.
# TV domine largement (coef ≈ 91.8). Les coefficients des influenceurs sont proches de 0.

# %% [markdown]
# ## 7.4 SHAP — Explicabilité Avancée
# 
# SHAP décompose **chaque prédiction** en contributions individuelles. Il répond à :
# *"Pourquoi le modèle prédit 180 M€ pour cette campagne spécifique ?"*

# %%
SHAP_OK = False
try:
    import shap

    explainer = shap.TreeExplainer(gb_inner)
    shap_vals = explainer.shap_values(X_test_proc)

    # Summary plot (global : importance + direction)
    print("📊 SHAP Summary Plot — importance globale + direction de l'impact")
    shap.summary_plot(shap_vals, X_test_proc, feature_names=all_feature_names, show=True)

    # Bar plot
    print("\n📊 SHAP Bar Plot — importance absolue")
    shap.summary_plot(shap_vals, X_test_proc, feature_names=all_feature_names,
                      plot_type="bar", show=True)

    # Dependence plot TV (saturation visible)
    print("\n📊 SHAP Dependence Plot — TV")
    shap.dependence_plot(all_feature_names.index("TV"), shap_vals, X_test_proc,
                         feature_names=all_feature_names, show=True)

    # Waterfall (explication locale - observation 0)
    print("\n📊 SHAP Waterfall — Explication d'une prédiction individuelle")
    print(f"   Observation #0 : Prédit = {gb_pred[0]:.2f} M€ | Réel = {y_test.iloc[0]:.2f} M€")
    shap.plots.waterfall(shap.Explanation(
        values=shap_vals[0], base_values=explainer.expected_value,
        data=X_test_proc[0], feature_names=all_feature_names
    ), show=True)

    mean_shap = np.abs(shap_vals).mean(0)
    print("\n📊 Importance SHAP globale (mean |SHAP|) :")
    for idx in np.argsort(mean_shap)[::-1]:
        print(f"   {all_feature_names[idx]:20s}: {mean_shap[idx]:.4f}")

    SHAP_OK = True

except ImportError:
    print("⚠️ SHAP non installé → pip install shap")
    print("   Les analyses Feature Importance + Permutation ci-dessus fournissent")
    print("   une interprétabilité solide en attendant.")
except Exception as e:
    print(f"⚠️ Erreur SHAP : {e}")

# %% [markdown]
# ### 📝 Interprétation — SHAP
# 
# Si SHAP est installé, les graphiques révèlent :
# 
# 1. **Summary Plot** : chaque point = une campagne. Les points rouges (TV élevé) ont un
#    SHAP value élevé → TV augmente la prédiction. C'est l'impact **directionnel**.
# 
# 2. **Dependence Plot TV** : montre la relation SHAP value ↔ valeur de TV. Si la courbe
#    s'aplatit à droite → **saturation** (rendement décroissant).
# 
# 3. **Waterfall** : décompose UNE prédiction. Ex: "Cette campagne prédit 250 M€ car
#    TV contribue +180 M€ par rapport à la moyenne, Radio +5 M€, etc."
# 
# 4. **Vs Feature Importance classique** : SHAP donne la **direction** de l'impact
#    (positif/négatif), pas seulement la magnitude.
# 
# > **⚠️ Causalité** : SHAP explique les *décisions du modèle*, pas les *causes réelles*.
# > Si TV est corrélé à un facteur confondant, SHAP attribuera l'impact à TV.

# %% [markdown]
# ---
# # 8. Analyse d'Erreurs

# %%
pipe_map = {"Linear Regression": (lr_pipe, lr_pred), "Random Forest": (rf_pipe, rf_pred),
            "Gradient Boosting": (gb_pipe, gb_pred), "MLP (Deep Learning)": (mlp_pipe, mlp_pred)}
best_pipe, best_pred = pipe_map[best_name]
residuals = y_test.values - best_pred
abs_err = np.abs(residuals)

print(f"📊 Analyse des erreurs — {best_name}")
print(f"   Erreur moyenne   : {residuals.mean():.4f}  (≈0 → pas de biais)")
print(f"   Std erreurs      : {residuals.std():.4f}")
print(f"   Max erreur abs   : {abs_err.max():.1f} M€")
print(f"   Médiane erreur   : {np.median(abs_err):.2f} M€")
print(f"   P90 erreur       : {np.percentile(abs_err, 90):.2f} M€")

print(f"\n📋 Top 10 erreurs :")
err_df = pd.DataFrame({"Réel": y_test.values, "Prédit": best_pred.round(2),
                        "Erreur": residuals.round(2), "Abs": abs_err.round(2)})
display(err_df.nlargest(10,"Abs")) if "display" in dir() else print(err_df.nlargest(10,"Abs").to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].scatter(best_pred, residuals, alpha=0.3, s=12, color="#4C72B0")
axes[0].axhline(0, color="red", linestyle="--", lw=2)
axes[0].set_xlabel("Prédictions"); axes[0].set_ylabel("Résidus")
axes[0].set_title(f"Résidus vs Prédictions", fontweight="bold")

sorted_res = np.sort(residuals)
norm_q = np.sort(np.random.RandomState(42).normal(residuals.mean(), residuals.std(), len(residuals)))
axes[1].scatter(norm_q, sorted_res, alpha=0.3, s=12, color="#4C72B0")
lims = [min(norm_q.min(), sorted_res.min()), max(norm_q.max(), sorted_res.max())]
axes[1].plot(lims, lims, "r--", lw=2)
axes[1].set_xlabel("Quantiles théoriques"); axes[1].set_ylabel("Quantiles observés")
axes[1].set_title("Q-Q Plot des Résidus", fontweight="bold")

plt.tight_layout()
plt.show()

# %% [markdown]
# ### 📝 Interprétation — Analyse d'Erreurs
# 
# - **Erreur moyenne ≈ 0** : pas de biais systématique (le modèle ne sur/sous-estime pas)
# - **90% des erreurs < P90** : la grande majorité des prédictions sont très précises
# - **Erreur max** : un outlier isolé, probablement une campagne atypique
# - **Q-Q Plot** : les résidus suivent approximativement une loi normale → hypothèses vérifiées
# 
# **Pistes d'amélioration** :
# - Ajouter des features (saisonnalité, durée de campagne, catégorie produit)
# - Collecter plus de données sur les cas extrêmes
# - Modèle dédié pour les campagnes hors norme (> 300 M€ de ventes)

# %% [markdown]
# ---
# # 9. Bonus — Classification (High/Medium/Low Performance)
# 
# On ajoute une tâche de classification avec ROC-AUC, class_weight, et classification_report.

# %%
le = LabelEncoder()
y_clf = le.fit_transform(df["Performance_Label"])
cls_names = le.classes_

X_tr_c, X_te_c, y_tr_c, y_te_c = train_test_split(
    df[features_base], y_clf, test_size=0.2, random_state=42, stratify=y_clf)

# Analyse déséquilibre
tr_counts = np.bincount(y_tr_c)
imb = tr_counts.max() / tr_counts.min()
cw = "balanced" if imb > 1.5 else None

print(f"📊 Classes : {list(cls_names)}")
for i, c in enumerate(cls_names):
    print(f"   {c}: {tr_counts[i]} ({tr_counts[i]/len(y_tr_c)*100:.1f}%)")
print(f"   Ratio max/min: {imb:.2f} →", "⚠️ class_weight='balanced'" if cw else "✅ Équilibré")

fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(cls_names, tr_counts, color=["#C44E52","#f39c12","#55A868"], edgecolor="white")
ax.set_title("Distribution des Classes (Train)", fontweight="bold")
for i, v in enumerate(tr_counts):
    ax.text(i, v+10, f"{v}", ha="center", fontweight="bold")
plt.tight_layout()
plt.show()

# %%
clf_pipes = {
    "Logistic Regression": Pipeline([("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42, class_weight=cw))]),
    "Random Forest Clf": Pipeline([("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(n_estimators=200, max_depth=15,
                                              random_state=42, class_weight=cw))]),
    "Gradient Boosting Clf": Pipeline([("preprocessor", preprocessor),
        ("classifier", GradientBoostingClassifier(n_estimators=200, max_depth=5,
                                                   learning_rate=0.1, random_state=42))]),
    "MLP Clf": Pipeline([("preprocessor", preprocessor),
        ("classifier", MLPClassifier(hidden_layer_sizes=(128,64,32), max_iter=500,
                                      random_state=42, early_stopping=True))]),
}

clf_res, clf_preds, clf_probas = [], {}, {}
for nm, pipe in clf_pipes.items():
    pipe.fit(X_tr_c, y_tr_c)
    yp = pipe.predict(X_te_c)
    clf_preds[nm] = yp

    roc = 0.0
    clf_obj = pipe.named_steps["classifier"]
    if hasattr(clf_obj, "predict_proba"):
        proba = clf_obj.predict_proba(preprocessor.transform(X_te_c))
        clf_probas[nm] = proba
        try: roc = roc_auc_score(y_te_c, proba, multi_class="ovr", average="macro")
        except: pass

    m = {"Model": nm, "Accuracy": round(accuracy_score(y_te_c, yp), 4),
         "Precision": round(precision_score(y_te_c, yp, average="macro", zero_division=0), 4),
         "Recall": round(recall_score(y_te_c, yp, average="macro", zero_division=0), 4),
         "F1-Score": round(f1_score(y_te_c, yp, average="macro", zero_division=0), 4),
         "ROC-AUC": round(roc, 4)}
    clf_res.append(m)
    print(f"\n📌 {nm}: Acc={m['Accuracy']} | F1={m['F1-Score']} | AUC={m['ROC-AUC']}")
    print(classification_report(y_te_c, yp, target_names=cls_names))

clf_comp = pd.DataFrame(clf_res)
print("📋 Comparatif Classification :")
display(clf_comp) if "display" in dir() else print(clf_comp.to_string(index=False))
clf_comp.to_csv(os.path.join(OUTPUT_DIR, "model_comparison_classification.csv"), index=False)

# Confusion matrices
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
for ax, (nm, pr) in zip(axes.ravel(), clf_preds.items()):
    cm = confusion_matrix(y_te_c, pr)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=cls_names, yticklabels=cls_names)
    ax.set_title(f"{nm}\nAcc = {accuracy_score(y_te_c, pr):.4f}", fontweight="bold")
    ax.set_xlabel("Prédit"); ax.set_ylabel("Réel")
plt.suptitle("Matrices de Confusion", fontsize=16, fontweight="bold", y=1.02)
plt.tight_layout()
plt.show()

# ROC Curves
if clf_probas:
    fig, ax = plt.subplots(figsize=(10, 7))
    for (nm, proba), col in zip(clf_probas.items(), ["#4C72B0","#55A868","#C44E52","#8172B3"]):
        auc_v = roc_auc_score(y_te_c, proba, multi_class="ovr", average="macro")
        fpr, tpr, _ = roc_curve((y_te_c == 0).astype(int), proba[:, 0])
        ax.plot(fpr, tpr, color=col, lw=2, label=f"{nm} (AUC={auc_v:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves (Class 'High' — One vs Rest)", fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.show()

# %% [markdown]
# ### 📝 Interprétation — Classification
# 
# Tous les modèles de classification obtiennent une accuracy > 96% et un **ROC-AUC > 0.997**.
# C'est excellent mais attendu, car la relation Sales ↔ budgets est très forte :
# les classes Low/Medium/High se séparent facilement sur l'axe TV.
# 
# **ROC-AUC** mesure la capacité de discrimination indépendamment du seuil de décision.
# Un AUC de 0.999 = **quasi-parfait**.
# 
# **class_weight** : les classes sont équilibrées (~33% chacune), donc pas de repondération
# nécessaire. Si elles avaient été déséquilibrées, `class_weight='balanced'` aurait corrigé
# le biais vers la classe majoritaire.
# 
# Les **matrices de confusion** montrent très peu d'erreurs, principalement entre Medium et
# les classes adjacentes (Low ou High), ce qui est logique pour des frontières basées sur
# des quantiles.

# %% [markdown]
# ---
# # 10. Sauvegarde du Meilleur Modèle

# %%
# Pipeline complet + modèle seul + preprocessor + métadonnées
joblib.dump(best_pipe, os.path.join(MODEL_DIR, "best_pipeline.joblib"))
best_inner = best_pipe.named_steps["regressor"]
joblib.dump(best_inner, os.path.join(MODEL_DIR, "best_regression_model.joblib"))
joblib.dump(preprocessor, os.path.join(MODEL_DIR, "preprocessor.joblib"))

metadata = {
    "best_model": best_name,
    "metrics": {k: str(v) for k, v in zip(comp_df.columns, comp_df.loc[best_idx].values)},
    "features": features_base,
    "numerical_features": numerical_features,
    "categorical_features": categorical_features,
    "all_feature_names": all_feature_names,
    "target": "Sales",
    "best_params": {k.replace("regressor__",""): str(v) for k, v in grid.best_params_.items()},
    "shap_available": SHAP_OK,
}
with open(os.path.join(MODEL_DIR, "model_metadata.json"), "w") as f:
    json.dump(metadata, f, indent=2, default=str)

# Sauvegarder tous les modèles
for nm, mdl in {"Linear Regression": lr_inner, "Random Forest": rf_inner,
                 "Gradient Boosting": gb_inner, "MLP (Deep Learning)": mlp_inner}.items():
    safe = nm.lower().replace(" ","_").replace("(","").replace(")","")
    joblib.dump(mdl, os.path.join(MODEL_DIR, f"{safe}.joblib"))

for nm, pipe in pipe_map.items():
    safe = nm.lower().replace(" ","_").replace("(","").replace(")","")
    joblib.dump(pipe, os.path.join(MODEL_DIR, f"pipeline_{safe}.joblib"))

joblib.dump(le, os.path.join(MODEL_DIR, "label_encoder.joblib"))

print(f"🏆 Meilleur modèle sauvegardé : {best_name} (R² = {best_r2})")
print(f"   📁 models/best_pipeline.joblib")
print(f"   📁 models/best_regression_model.joblib")
print(f"   📁 models/preprocessor.joblib")
print(f"   📁 models/model_metadata.json")

# %% [markdown]
# ---
# # ✅ Conclusion
# 
# ## Résumé des résultats
# 
# | Aspect | Résultat |
# |--------|---------|
# | **Meilleur modèle** | Gradient Boosting (R² = 0.999, RMSE ≈ 3.5 M€) |
# | **Variable clé** | TV domine à 99.5% de l'importance |
# | **Deep Learning** | Non justifié ici (relation quasi-linéaire) |
# | **Classification** | Accuracy > 97%, ROC-AUC > 0.997 |
# | **Overfitting** | Aucun modèle ne sur-apprend |
# 
# ## Recommandations business (CMO)
# 
# 1. **Priorisez TV** : chaque M€ investi génère ~3.5 M€ de ventes. C'est le canal à ROI maximum.
# 2. **Complétez avec Radio** : impact secondaire mais réel. Bon complément multicanal.
# 3. **Social Media en branding** : pas de ROI direct mesurable sur les ventes,
#    mais utile pour la notoriété et la visibilité.
# 4. **Type d'influenceur** : pas de différence significative dans ce dataset.
#    Privilégiez le canal plutôt que le type d'influenceur.
# 
# ## Limites et pistes d'amélioration
# 
# - **Données synthétiques** : les résultats R² > 0.99 sont inhabituels en conditions réelles
# - **Variables manquantes** : saisonnalité, durée de campagne, catégorie produit
# - **Causalité** : une analyse d'inférence causale (A/B test, IV) serait nécessaire
# - **Saturation** : le dataset ne couvre pas les budgets TV > 100 M€
