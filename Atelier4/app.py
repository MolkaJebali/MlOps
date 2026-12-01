"""API REST exposant la fonction predict() du modèle (Atelier 4)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException

# Importer model_pipeline rend importables les classes du modèle pour joblib
from model_pipeline import load_model

# Chemins calculés depuis l'emplacement du fichier : valables quel que soit
# le dossier d'où l'on lance uvicorn ou Prefect.
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
COLUMNS_PATH = BASE_DIR / "columns.json"

app = FastAPI(title="API de prédiction HbA1c")

try:
    model = load_model(str(MODEL_PATH))
    print(f"Model loaded from {MODEL_PATH}")
except Exception as exc:
    model = None
    print(f"Erreur de chargement du modèle ({MODEL_PATH}) : {exc}")

# Liste ordonnée des colonnes attendues par le modèle (créée par generer_exemples.py)
COLUMNS = None
if COLUMNS_PATH.exists():
    COLUMNS = json.loads(COLUMNS_PATH.read_text(encoding="utf-8"))


@app.post("/predict")
def predict(features: dict):
    """
    Effectue une prédiction en fonction des caractéristiques fournies.

    Args:
        features (dict): dictionnaire contenant les caractéristiques.
    Returns:
        dict: dictionnaire avec la prédiction du modèle.
    Raises:
        HTTPException: si une erreur survient pendant la prédiction.
    """
    if model is None:
        raise HTTPException(status_code=500, detail="Modèle non chargé")
    try:
        df = pd.DataFrame([features])
        if COLUMNS is not None:
            manquantes = [c for c in COLUMNS if c not in df.columns]
            if manquantes:
                raise ValueError(f"Colonnes manquantes : {manquantes[:10]}")
            df = df[COLUMNS]
        pred = np.ravel(model.predict(df))[0]
        valeur = pred.item() if hasattr(pred, "item") else str(pred)
        return {"prediction": valeur}
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Erreur de prédiction : {exc}"
        ) from exc
