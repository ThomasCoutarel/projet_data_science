# Marketing ROI Optimizer — Système Intelligent Multi-Modèles

**Projet M2 Data Engineering — EFREI 2025**

Système d'aide à la décision pour l'optimisation du retour sur investissement marketing, basé sur le Machine Learning et le Deep Learning.

---

## Objectif

Prédire le **volume de ventes** généré par une combinaison de budgets marketing (TV, Radio, Social Media, Influenceur) et identifier les canaux les plus performants pour optimiser le ROI.

**Tâches réalisées**
- **Régression** : prédiction du volume de ventes (tâche principale du sujet)
- **Classification** : identification de campagnes High / Medium / Low Performance (bonus)

---

## Structure du projet

```
marketing_roi_project/
├── README.md
├── requirements.txt
│
├── data/
│   └── marketing_and_sales.csv          Dataset (4566 campagnes)
│
├── notebooks/
│   ├── analysis.ipynb                   Notebook d'analyse complète
│   └── analysis.py                      Version script du notebook
│
├── src/
│   ├── data_preprocessing.py            Pipeline de preprocessing (sklearn)
│   └── evaluation.py                    Métriques et visualisations
│
├── models/
│   ├── best_regression_model.joblib     Gradient Boosting (modèle final)
│   ├── preprocessor.joblib              ColumnTransformer entraîné
│   ├── model_metadata.json              Métriques + hyperparamètres
│   ├── linear_regression.joblib
│   ├── random_forest.joblib
│   ├── gradient_boosting.joblib
│   ├── mlp_deep_learning.joblib
│   └── label_encoder.joblib             Pour le bonus classification
│
├── api/
│   └── main.py                          API REST FastAPI
│
├── dashboard/
│   └── app.py                           Dashboard Streamlit (4 onglets)
│
└── outputs/
    ├── 01_missing_values.png            17 visualisations EDA + ML
    ├── ...
    └── cross_validation_results.csv     CSV de résultats
```

---

## Modèles implémentés

Quatre modèles entraînés selon une progression du plus simple au plus complexe, conformément au cahier des charges :

| # | Modèle               | Type           | R² Test    | RMSE Test | MAPE  |
|---|----------------------|----------------|------------|-----------|-------|
| 1 | Régression Linéaire  | Baseline       | 0.9960     | 5.879     | 1.87% |
| 2 | Random Forest        | Ensemble       | 0.9982     | 3.983     | 1.97% |
| 3 | **Gradient Boosting**| **Boosting**   | **0.9987** | **3.400** | 1.85% |
| 4 | MLP (128–64–32)      | Deep Learning  | 0.9961     | 5.811     | 1.97% |

🏆 **Modèle final : Gradient Boosting Regressor** — sélectionné après GridSearchCV (24 combinaisons, 3-fold). Hyperparamètres retenus : `learning_rate=0.05, max_depth=6, n_estimators=200, subsample=0.8`. Écart Train/Test = 0.0007 → pas d'overfitting marqué.

---

## Installation et lancement

### 1. Installation des dépendances

```bash
pip install -r requirements.txt
```

### 2. Exécuter l'analyse ML

Le notebook est l'environnement d'exécution recommandé :

```bash
jupyter notebook notebooks/analysis.ipynb
```

### 3. Lancer l'API (FastAPI)

L'API doit tourner avant le dashboard, qui en dépend.

```bash
uvicorn api.main:app --reload --port 8000
```

Documentation Swagger interactive : `http://localhost:8000/docs`

### 4. Lancer le dashboard (Streamlit)

```bash
streamlit run dashboard/app.py
```

---

## API REST

Architecture : `Frontend Streamlit → API FastAPI → Modèle Gradient Boosting`. Le dashboard ne charge **jamais** le modèle directement — toutes les prédictions transitent par l'API.

| Méthode | Endpoint      | Description                                  |
|---------|---------------|----------------------------------------------|
| GET     | `/health`     | État du service et chargement du modèle      |
| GET     | `/model-info` | Métriques, features et hyperparamètres       |
| POST    | `/predict`    | Prédiction des ventes pour un mix marketing  |

### Exemple — Requête

```json
POST /predict
{
    "TV": 50,
    "Radio": 20,
    "Social_Media": 5,
    "Influencer": "Macro"
}
```

### Exemple — Réponse

```json
{
    "predicted_sales": 182.45,
    "total_budget": 75.0,
    "estimated_roi": 2.43,
    "input_data": { "TV": 50, "Radio": 20, "Social_Media": 5, "Influencer": "Macro" },
    "model_used": "Gradient Boosting",
    "warnings": []
}
```

### Gestion des erreurs

L'API couvre les trois catégories de validation exigées par le cahier des charges (EF5, p.16) :

- **Features manquantes** → `422` avec le nom du champ absent
- **Types incorrects** → `422` avec le type attendu vs reçu (chaîne, liste, null…)
- **Valeurs hors plage** → `422` avec les bornes acceptables

Bonus : détection des erreurs de syntaxe JSON (guillemets, virgules, accolades) avec message explicite. Une couche de warnings d'extrapolation alerte également quand l'input sort de la plage 1%–99% du training set, sans bloquer la prédiction.

---

## Dashboard

Le dashboard Streamlit comprend 4 onglets :

1. **Vue d'ensemble** — KPIs marketing (ventes moyennes, budget moyen, ROI, distribution)
2. **Simulateur** — Saisie d'un mix budgétaire, prédiction en direct via l'API, comparaison de scénarios
3. **Modèles** — Comparaison des 4 modèles (R² Train/Test, RMSE, validation croisée 5-fold, résidus)
4. **Canaux** — Importance des variables, corrélations, ROI par canal, analyse par influenceur

---

## Résultats clés

**Interprétabilité**
- TV est le facteur dominant (~99,5 % de l'importance) pour la prédiction des ventes
- Radio a un impact modéré mais significatif
- Social Media a une influence faible dans le modèle (malgré un ROI brut élevé, biaisé par les ordres de grandeur)
- Le type d'influenceur a un impact limité, capté principalement par les modèles non-linéaires

**Recommandations métier**
1. Prioriser le budget TV pour maximiser les ventes
2. Compléter avec Radio pour un rendement supplémentaire
3. Utiliser Social Media pour du branding plutôt que de la conversion directe
4. Le type d'influenceur n'est pas un levier principal dans ce contexte

---

## Technologies

- **Python 3.10+**
- **scikit-learn** — LinearRegression, RandomForest, GradientBoosting, MLPRegressor, GridSearchCV, Pipeline
- **pandas / numpy** — Manipulation de données
- **matplotlib / seaborn** — Visualisations EDA et diagnostics
- **FastAPI** — API REST avec validation Pydantic et doc Swagger auto
- **Streamlit** — Dashboard interactif
- **joblib** — Sérialisation des modèles et du préprocesseur

---

## Auteur

Projet M2 Data Engineering & AI — EFREI 2025
