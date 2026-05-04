"""
=============================================================================
 API REST - Marketing ROI Optimizer
 Framework : FastAPI

 Architecture : Front (Streamlit) → API (ce fichier) → Modèle (.joblib)

 ENDPOINTS
 ---------
   GET  /health      → état du service + modèle chargé
   GET  /model-info  → métriques + features + meilleurs hyperparamètres
   POST /predict     → prédiction des ventes pour un mix marketing

 GESTION DES ERREURS — couvre les 3 catégories du cahier des charges p.16 :
 ----------------------------------------------------------------------------
   • Features manquantes      → 422, message indiquant le champ absent
   • Types incorrects         → 422, message décrivant ce qui a été reçu
   • Valeurs hors plage       → 422, message avec les bornes attendues
   • JSON cassé (bonus)       → 422, message expliquant le problème de syntaxe

 LANCEMENT
 ---------
   uvicorn api.main:app --reload --port 8000
   Documentation auto : http://localhost:8000/docs
=============================================================================
"""
import json
import os
from enum import Enum

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, model_validator

# ════════════════════════════════════════════════════════════════════════
#  CHEMINS
# ════════════════════════════════════════════════════════════════════════
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "..", "models")


# ════════════════════════════════════════════════════════════════════════
#  BORNES — calibrées sur marketing_and_sales.csv (4566 campagnes)
# ════════════════════════════════════════════════════════════════════════
TRAINING_RANGES = {
    "TV":           {"min": 10.00, "max": 100.00, "q1": 11.00, "q99": 100.00},
    "Radio":        {"min":  0.00, "max":  48.87, "q1":  0.68, "q99":  38.22},
    "Social_Media": {"min":  0.00, "max":  13.98, "q1":  0.05, "q99":   9.02},
}

HARD_LIMITS = {
    "TV":           (0.0, 150.0),
    "Radio":        (0.0,  75.0),
    "Social_Media": (0.0,  21.0),
}


# ════════════════════════════════════════════════════════════════════════
#  CHARGEMENT DU MODÈLE
# ════════════════════════════════════════════════════════════════════════
try:
    model = joblib.load(os.path.join(MODEL_DIR, "best_regression_model.joblib"))
    preprocessor = joblib.load(os.path.join(MODEL_DIR, "preprocessor.joblib"))
    with open(os.path.join(MODEL_DIR, "model_metadata.json"), "r") as f:
        metadata = json.load(f)
    MODEL_LOADED = True
except Exception as e:
    MODEL_LOADED = False
    metadata = {}
    print(f"[ERREUR] Chargement du modèle échoué : {e}")


# ════════════════════════════════════════════════════════════════════════
#  SCHÉMAS PYDANTIC
# ════════════════════════════════════════════════════════════════════════
class InfluencerType(str, Enum):
    MEGA  = "Mega"
    MACRO = "Macro"
    MICRO = "Micro"
    NANO  = "Nano"


class PredictionRequest(BaseModel):
    """Payload d'entrée pour POST /predict."""
    TV: float = Field(
        ...,
        ge=HARD_LIMITS["TV"][0],
        le=HARD_LIMITS["TV"][1],
        description=(
            f"Budget TV en M€. Plage du training set : "
            f"{TRAINING_RANGES['TV']['min']}–{TRAINING_RANGES['TV']['max']} M€."
        ),
        examples=[50.0],
    )
    Radio: float = Field(
        ...,
        ge=HARD_LIMITS["Radio"][0],
        le=HARD_LIMITS["Radio"][1],
        description=(
            f"Budget Radio en M€. Plage du training set : "
            f"{TRAINING_RANGES['Radio']['min']}–{TRAINING_RANGES['Radio']['max']} M€."
        ),
        examples=[20.0],
    )
    Social_Media: float = Field(
        ...,
        ge=HARD_LIMITS["Social_Media"][0],
        le=HARD_LIMITS["Social_Media"][1],
        description=(
            f"Budget Social Media en M€. Plage du training set : "
            f"{TRAINING_RANGES['Social_Media']['min']}–{TRAINING_RANGES['Social_Media']['max']} M€."
        ),
        examples=[5.0],
    )
    Influencer: InfluencerType = Field(
        ...,
        description="Type d'influenceur (Mega, Macro, Micro, Nano).",
        examples=["Macro"],
    )

    @model_validator(mode="after")
    def total_budget_must_be_positive(self) -> "PredictionRequest":
        if (self.TV + self.Radio + self.Social_Media) == 0:
            raise ValueError(
                "Budget total nul : au moins un des trois canaux "
                "(TV, Radio, Social_Media) doit être strictement > 0."
            )
        return self

    model_config = {
        "json_schema_extra": {
            "example": {
                "TV": 50.0,
                "Radio": 20.0,
                "Social_Media": 5.0,
                "Influencer": "Macro",
            }
        }
    }


class PredictionResponse(BaseModel):
    predicted_sales: float
    total_budget:    float
    estimated_roi:   float
    input_data:      dict
    model_used:      str
    warnings:        list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str


class ErrorResponse(BaseModel):
    error: str
    details: list[dict] | str


# ════════════════════════════════════════════════════════════════════════
#  APPLICATION FASTAPI
# ════════════════════════════════════════════════════════════════════════
app = FastAPI(
    title="Marketing ROI Prediction API",
    description=(
        "**API d'inférence pour la prédiction des ventes marketing.**\n\n"
        "Architecture : `Front (Streamlit) → API (FastAPI) → Modèle Gradient Boosting`\n\n"
        "**Modèle servi** : Gradient Boosting Regressor "
        "(R²_test = 0.9987, RMSE = 3.40 M€, MAE = 2.52 M€)"
    ),
    version="1.2.0",
)


# ════════════════════════════════════════════════════════════════════════
#  HELPERS POUR LES MESSAGES D'ERREUR
# ════════════════════════════════════════════════════════════════════════
def _french_type(value) -> str:
    """Renvoie une description française du type Python reçu."""
    if value is None:
        return "null"
    if isinstance(value, bool):  # avant int car bool hérite d'int
        return "un booléen"
    if isinstance(value, str):
        return "une chaîne de caractères"
    if isinstance(value, list):
        return "une liste"
    if isinstance(value, dict):
        return "un objet JSON"
    if isinstance(value, (int, float)):
        return "un nombre"
    return type(value).__name__


def _explain_json_syntax(raw_msg: str) -> str:
    """
    Traduit l'erreur du parseur JSON Python (json.JSONDecodeError) en français.
    Couvre les cas typiques : guillemets manquants, virgules en trop, accolades
    déséquilibrées, etc.
    """
    m = raw_msg.lower()
    if "expecting property name enclosed in double quotes" in m:
        return (
            "Une clé est mal formée. Causes possibles : nom de clé sans "
            "guillemets doubles (écrire \"TV\" et non TV ou 'TV'), ou "
            "virgule en trop avant l'accolade fermante '}'."
        )
    if "unterminated string" in m:
        return (
            "Une chaîne de caractères n'est pas fermée : il manque "
            "un guillemet double de fin."
        )
    if "expecting ',' delimiter" in m:
        return "Une virgule est manquante entre deux champs du JSON."
    if "expecting ':' delimiter" in m:
        return "Il manque un deux-points ':' entre une clé et sa valeur."
    if "expecting value" in m:
        return (
            "Une valeur est manquante (clé sans valeur, virgule en trop "
            "avant '}', ou caractère inattendu)."
        )
    if "extra data" in m:
        return (
            "Du contenu suit la fin de l'objet JSON (accolade '}' fermée "
            "trop tôt, ou plusieurs objets concaténés)."
        )
    return "syntaxe JSON invalide — vérifiez accolades, guillemets et virgules."


# ════════════════════════════════════════════════════════════════════════
#  EXCEPTION HANDLERS — un message personnalisé par cas
# ════════════════════════════════════════════════════════════════════════
@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    """
    Reformate les erreurs Pydantic en messages français explicites.
    Renvoie 422 — convention FastAPI pour validation échouée.
    """
    errors = []
    for err in exc.errors():
        loc_parts = [str(p) for p in err["loc"] if p != "body"]
        loc       = " → ".join(loc_parts) if loc_parts else "body"
        field     = loc_parts[-1] if loc_parts else None
        err_type  = err.get("type", "")
        value     = err.get("input")
        ctx       = err.get("ctx", {}) or {}

        # ── Corps JSON cassé (guillemets, virgules, accolades) ─────────────
        if err_type == "json_invalid":
            raw = str(ctx.get("error", err.get("msg", "")))
            msg = (
                f"Le corps de la requête n'est pas un JSON valide. "
                f"{_explain_json_syntax(raw)}"
            )
            loc = "body"

        # ── Corps vide ou pas un objet JSON ────────────────────────────────
        elif err_type in ("model_attributes_type", "dict_type", "json_type"):
            msg = (
                f"Le corps de la requête doit être un objet JSON entre "
                f"accolades {{ ... }}, pas {_french_type(value)}."
            )
            loc = "body"

        # ── Champ obligatoire manquant ─────────────────────────────────────
        elif err_type == "missing":
            msg = (
                f"Le champ '{field}' est obligatoire mais n'a pas été fourni. "
                f"Les 4 champs requis sont : TV, Radio, Social_Media, Influencer."
            )

        # ── Nombre attendu, mais reçu une chaîne non convertible ───────────
        elif err_type == "float_parsing":
            hint = ""
            if isinstance(value, str) and "," in value:
                hint = (
                    " Astuce : utilisez un point comme séparateur décimal "
                    "(50.5) et non une virgule."
                )
            msg = (
                f"Le champ '{field}' doit être un nombre (ex. 50 ou 50.5). "
                f"Reçu une chaîne non numérique : {value!r}.{hint}"
            )
        elif err_type == "int_parsing":
            msg = (
                f"Le champ '{field}' doit être un entier (ex. 50). "
                f"Reçu une chaîne non convertible : {value!r}."
            )

        # ── Nombre attendu, mais reçu null / liste / dict / booléen ────────
        elif err_type in ("float_type", "int_type"):
            msg = (
                f"Le champ '{field}' doit être un nombre, "
                f"pas {_french_type(value)} (reçu : {value!r})."
            )

        # ── Chaîne attendue, mais reçu un autre type ───────────────────────
        elif err_type == "string_type":
            msg = (
                f"Le champ '{field}' doit être une chaîne entre guillemets "
                f"doubles (ex. \"Macro\"), pas {_french_type(value)} "
                f"(reçu : {value!r})."
            )

        # ── Booléen attendu, mais reçu autre chose ─────────────────────────
        elif err_type == "bool_parsing":
            msg = (
                f"Le champ '{field}' doit être un booléen (true / false). "
                f"Reçu : {value!r}."
            )

        # ── Valeur hors plage (basse) ──────────────────────────────────────
        elif err_type == "greater_than_equal":
            limit = HARD_LIMITS.get(field, (None, None))[0]
            msg = (
                f"Le champ '{field}' = {value} est trop bas : doit être ≥ {limit}. "
                f"Un budget marketing ne peut pas être négatif."
            )

        # ── Valeur hors plage (haute) ──────────────────────────────────────
        elif err_type == "less_than_equal":
            limit     = HARD_LIMITS.get(field, (None, None))[1]
            train_max = TRAINING_RANGES.get(field, {}).get("max")
            msg = (
                f"Le champ '{field}' = {value} est trop haut : doit être ≤ {limit}. "
                f"Le training set ne contient pas de valeurs au-delà de "
                f"{train_max} M€ pour {field} — au-delà, le modèle extrapole."
            )

        # ── Influenceur invalide (NE PAS MODIFIER — message validé) ────────
        elif err_type == "enum":
            msg = (
                f"valeur invalide ({value!r}) pour {field} : "
                f"valeurs acceptées = ['Mega', 'Macro', 'Micro', 'Nano']."
            )

        # ── Validateur métier (ex. budget total = 0) ───────────────────────
        elif err_type == "value_error":
            msg = err["msg"].replace("Value error, ", "")

        # ── Cas non couvert : message brut Pydantic en dernier recours ─────
        else:
            msg = err["msg"]

        errors.append({
            "field": loc,
            "type": err_type,
            "message": msg,
            "value_received": value,
        })

    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"error": "Validation échouée sur le payload", "details": errors},
    )


@app.exception_handler(HTTPException)
async def http_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail, "details": exc.detail},
    )


# ════════════════════════════════════════════════════════════════════════
#  HELPER MÉTIER — détection d'extrapolation (warnings, pas erreurs)
# ════════════════════════════════════════════════════════════════════════
def detect_extrapolation(req: PredictionRequest) -> list[str]:
    warnings = []
    for field, value in [("TV", req.TV), ("Radio", req.Radio),
                          ("Social_Media", req.Social_Media)]:
        ranges = TRAINING_RANGES[field]
        if value < ranges["q1"]:
            warnings.append(
                f"{field}={value} est sous le 1er percentile du training set "
                f"(q1%={ranges['q1']}). La prédiction est extrapolée."
            )
        elif value > ranges["q99"]:
            warnings.append(
                f"{field}={value} dépasse le 99e percentile du training set "
                f"(q99%={ranges['q99']}, max observé={ranges['max']}). "
                f"La prédiction est extrapolée et probablement peu fiable."
            )
    return warnings


# ════════════════════════════════════════════════════════════════════════
#  ENDPOINTS
# ════════════════════════════════════════════════════════════════════════
@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Système"],
    summary="État de santé du service",
    description=(
        "Vérifie que l'API est en ligne et que le modèle est correctement chargé.\n\n"
        "**Codes de réponse**\n"
        "- `200` : service disponible (voir `model_loaded` pour l'état du modèle)"
    ),
)
def health_check():
    return HealthResponse(
        status="healthy" if MODEL_LOADED else "degraded",
        model_loaded=MODEL_LOADED,
        model_name=metadata.get("best_model", "N/A"),
    )


@app.get(
    "/model-info",
    tags=["Système"],
    summary="Informations sur le modèle",
    description=(
        "Renvoie les métriques d'évaluation, les features attendues et les "
        "hyperparamètres du modèle final.\n\n"
        "Lecture du fichier `model_metadata.json` généré par le notebook "
        "`analysis.ipynb`.\n\n"
        "**Codes de réponse**\n"
        "- `200` : métadonnées disponibles\n"
        "- `503` : modèle non chargé"
    ),
    responses={503: {"model": ErrorResponse, "description": "Modèle non chargé"}},
)
def get_model_info():
    if not metadata:
        raise HTTPException(status_code=503, detail="Métadonnées non disponibles")
    return {
        "model_name":  metadata.get("best_model"),
        "features":    metadata.get("features"),
        "metrics":     metadata.get("metrics"),
        "best_params": metadata.get("best_params"),
        "target":      metadata.get("target", "Sales"),
    }


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Prédiction"],
    summary="Prédire les ventes pour un mix marketing donné",
    description=(
        "Prédit le volume de ventes (en M€) en fonction des budgets TV, Radio, "
        "Social Media et du type d'influenceur, via le modèle Gradient Boosting "
        "entraîné sur 4 566 campagnes.\n\n"
        "**Validation en cascade**\n"
        "1. Pydantic vérifie types et bornes physiques → 422 si KO\n"
        "2. Validateur métier : interdit budget total = 0 → 422\n"
        "3. Heuristique d'extrapolation : ajoute des `warnings[]` si l'input "
        "sort de la plage 1%–99% du training set.\n\n"
        "**Codes de réponse**\n"
        "- `200` : prédiction réussie (peut contenir des warnings d'extrapolation)\n"
        "- `422` : payload invalide (JSON cassé, type, plage, influenceur, budget=0)\n"
        "- `503` : modèle non chargé\n"
        "- `500` : erreur d'inférence inattendue\n\n"
        "**Exemple de payload**\n"
        "```json\n"
        '{ "TV": 50, "Radio": 20, "Social_Media": 5, "Influencer": "Macro" }\n'
        "```"
    ),
    responses={
        422: {"model": ErrorResponse, "description": "Payload invalide"},
        503: {"model": ErrorResponse, "description": "Modèle non disponible"},
    },
)
def predict_sales(request: PredictionRequest):
    if not MODEL_LOADED:
        raise HTTPException(status_code=503, detail="Modèle non chargé")

    warnings_list = detect_extrapolation(request)

    # Le préprocesseur attend "Social Media" avec espace (cohérent avec le CSV)
    input_df = pd.DataFrame([{
        "TV":           request.TV,
        "Radio":        request.Radio,
        "Social Media": request.Social_Media,
        "Influencer":   request.Influencer.value,
    }])

    try:
        X_processed = preprocessor.transform(input_df)
        prediction  = float(model.predict(X_processed)[0])
        prediction  = max(0.0, prediction)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur lors de l'inférence : {str(e)}",
        )

    total_budget = request.TV + request.Radio + request.Social_Media
    roi          = prediction / total_budget if total_budget > 0 else 0.0

    return PredictionResponse(
        predicted_sales=round(prediction, 2),
        total_budget=round(total_budget, 2),
        estimated_roi=round(roi, 4),
        input_data={
            "TV":           request.TV,
            "Radio":        request.Radio,
            "Social_Media": request.Social_Media,
            "Influencer":   request.Influencer.value,
        },
        model_used=metadata.get("best_model", "Gradient Boosting"),
        warnings=warnings_list,
    )