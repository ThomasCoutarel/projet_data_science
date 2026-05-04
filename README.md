# 📊 Marketing ROI Optimizer - Système Intelligent Multi-Modèles

## Projet M2 Data Engineering - EFREI 2025

Système d'aide à la décision pour l'optimisation du retour sur investissement marketing, basé sur le Machine Learning et le Deep Learning.

---

## 📁 Structure du Projet

```
marketing_roi_project/
├── README.md                          # Documentation du projet
├── requirements.txt                   # Dépendances Python
│
├── data/
│   └── marketing_and_sales.csv        # Dataset (Kaggle)
│
├── notebooks/
│   └── analysis.py                    # Script d'analyse ML complet (notebook-style)
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py          # Module de préparation des données
│   └── evaluation.py                  # Module d'évaluation des modèles
│
├── models/
│   ├── best_regression_model.joblib   # Meilleur modèle (Gradient Boosting)
│   ├── preprocessor.joblib            # Pipeline de preprocessing
│   ├── model_metadata.json            # Métadonnées du modèle
│   ├── linear_regression.joblib       # Modèle 1
│   ├── random_forest.joblib           # Modèle 2
│   ├── gradient_boosting.joblib       # Modèle 3
│   ├── mlp_deep_learning.joblib       # Modèle 4 (Deep Learning)
│   └── label_encoder.joblib           # Encodeur pour classification
│
├── api/
│   └── main.py                        # API REST (FastAPI)
│
├── dashboard/
│   └── app.py                         # Dashboard interactif (Streamlit)
│
└── outputs/
    ├── 01_missing_values.png          # Valeurs manquantes
    ├── 02_distributions.png           # Distribution des variables
    ├── 03_boxplots.png                # Détection outliers
    ├── 04_correlation_matrix.png      # Matrice de corrélation
    ├── 05_budget_vs_sales.png         # Budget vs Ventes
    ├── 06_influencer_analysis.png     # Analyse influenceurs
    ├── 07_pairplot.png                # Pairplot
    ├── 08_model_comparison_bars.png   # Comparaison modèles
    ├── 09_pred_vs_actual.png          # Prédictions vs Réel
    ├── 10_residuals.png               # Distribution résidus
    ├── 11_overfitting_analysis.png    # Analyse overfitting
    ├── 12_cross_validation.png        # Validation croisée
    ├── 13_feature_importance_trees.png
    ├── 14_permutation_importance.png
    ├── 15_linear_coefficients.png
    ├── 16_error_analysis.png
    ├── 17_confusion_matrices.png
    ├── model_comparison_regression.csv
    ├── model_comparison_classification.csv
    └── cross_validation_results.csv
```

---

## 🎯 Objectif

Prédire le **volume de ventes** généré par une combinaison de budgets marketing (TV, Radio, Social Media, Influenceur) et identifier les canaux les plus performants pour optimiser le ROI.

**Tâches réalisées :**
- **Régression** : Prédiction des ventes (tâche principale)
- **Classification** : Identification de campagnes High/Medium/Low Performance (bonus)

---

## 🤖 Modèles Implémentés

| # | Modèle | Type | R² Test | RMSE Test | MAPE |
|---|--------|------|---------|-----------|------|
| 1 | Régression Linéaire | Baseline | 0.9960 | 5.879 | 1.87% |
| 2 | Random Forest | Ensemble | 0.9982 | 3.983 | 1.97% |
| 3 | **Gradient Boosting** | **Boosting** | **0.9984** | **3.710** | **1.92%** |
| 4 | MLP (3 couches) | Deep Learning | 0.9961 | 5.811 | 1.97% |

**🏆 Meilleur modèle : Gradient Boosting Regressor** (R² = 0.9984, RMSE = 3.71)

---

## 🚀 Installation et Lancement

### 1. Installation des dépendances

```bash
pip install -r requirements.txt
```

### 2. Exécuter l'analyse ML

```bash
cd marketing_roi_project
python notebooks/analysis.py
```

### 3. Lancer le Dashboard (Streamlit)

```bash
streamlit run dashboard/app.py
```

### 4. Lancer l'API (FastAPI)

```bash
cd marketing_roi_project
uvicorn api.main:app --reload --port 8000
```

Documentation Swagger disponible sur : `http://localhost:8000/docs`

---

## 📡 API Endpoints

| Méthode | Endpoint | Description |
|---------|----------|-------------|
| GET | `/health` | Vérification de l'état du service |
| POST | `/predict` | Prédiction des ventes |
| GET | `/model-info` | Informations sur le modèle |

### Exemple de requête `/predict`

```json
POST /predict
{
    "TV": 50,
    "Radio": 20,
    "Social_Media": 5,
    "Influencer": "Macro"
}
```

### Exemple de réponse

```json
{
    "predicted_sales": 182.45,
    "total_budget": 75.0,
    "estimated_roi": 2.43,
    "input_data": {...},
    "model_used": "Gradient Boosting"
}
```

---

## 📊 Dashboard

Le dashboard Streamlit comprend 5 onglets :

1. **KPIs Marketing** : Indicateurs clés, distribution des ventes, top/bottom campagnes
2. **Analyse des Canaux** : Impact de chaque canal, analyse par type d'influenceur
3. **Comparaison Modèles** : Tableau comparatif, analyse d'overfitting
4. **Simulateur Avancé** : Comparaison de 3 scénarios budgétaires
5. **Feature Importance** : Interprétabilité du modèle

---

## 🔍 Résultats Clés

### Interprétabilité
- **TV** est le facteur dominant (~99.5% de l'importance) pour la prédiction des ventes
- **Radio** a un impact modéré mais significatif
- **Social Media** a une influence plus faible
- **Le type d'influenceur** a un impact limité mais capté par les modèles non-linéaires

### Recommandations Métier
1. Prioriser le budget TV pour maximiser les ventes
2. Compléter avec Radio pour un rendement supplémentaire
3. Utiliser Social Media pour du branding plutôt que de la conversion directe
4. Le type d'influenceur n'est pas un levier principal dans ce contexte

---

## 🛠️ Technologies

- **Python 3.10+**
- **scikit-learn** : Modélisation ML (LinearRegression, RandomForest, GradientBoosting, MLPRegressor)
- **matplotlib / seaborn** : Visualisations EDA
- **Streamlit** : Dashboard interactif
- **FastAPI** : API REST
- **joblib** : Sérialisation des modèles

---

## 👤 Auteur

Projet M2 Data Engineering & AI - EFREI 2025
