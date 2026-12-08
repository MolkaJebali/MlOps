"""Interface web de test de l'API de prédiction HbA1c (Atelier 6, partie Excellence).

Le formulaire envoie un patient (186 variables préparées) à la route POST /predict
de l'API FastAPI et affiche la classe prédite du résultat du test HbA1c.
"""

import json
import os
from pathlib import Path

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://api_hba1c:8000/predict")
EXEMPLES = Path(__file__).resolve().parent / "examples"

# Exemples fournis : fichier -> (libellé affiché, classe réelle connue)
FICHIERS = {
    "exemple.json": ("Patient 1", "None"),
    "exemple_anormal.json": ("Patient 2", "Anormal"),
}

# Signification métier de chaque classe de la cible A1Cresult
SIGNIFICATION = {
    "Anormal": "résultat HbA1c anormal (supérieur à 7 %)",
    "Norm": "résultat HbA1c normal",
    "None": "examen HbA1c non réalisé",
}


def verifier_api(url):
    """Retourne (ok, message) selon que l'API répond ou non."""
    base = url.rsplit("/predict", 1)[0]
    try:
        r = requests.get(base + "/openapi.json", timeout=5)
        return r.ok, f"API joignable (HTTP {r.status_code})"
    except requests.RequestException as exc:
        return False, f"API injoignable : {exc.__class__.__name__}"


def predire(url, payload):
    """Appelle l'API ; retourne (prediction, erreur)."""
    try:
        r = requests.post(url, json=payload, timeout=30)
    except requests.RequestException as exc:
        return None, f"Impossible de joindre l'API ({exc.__class__.__name__})."
    if r.status_code == 200:
        return r.json().get("prediction"), None
    try:
        detail = r.json().get("detail", r.text)
    except ValueError:
        detail = r.text
    return None, f"Erreur {r.status_code} : {detail}"


st.set_page_config(page_title="Prédiction HbA1c", layout="centered")
st.title("Prédiction du résultat HbA1c")
st.caption(
    "Interface de test de l'API FastAPI (modèle Deux étages CatBoost). "
    "Classes : Anormal, Norm, None."
)

with st.sidebar:
    st.header("API")
    url = st.text_input("Adresse de la route /predict", API_URL)
    if st.button("Vérifier l'API"):
        ok, msg = verifier_api(url)
        (st.success if ok else st.error)(msg)

st.subheader("1. Choisir un patient")
mode = st.radio(
    "Source des données",
    ["Exemple prêt à l'emploi", "Téléverser un fichier JSON", "Coller du JSON"],
    horizontal=True,
)

payload, reelle = None, None
if mode == "Exemple prêt à l'emploi":
    dispo = [f for f in FICHIERS if (EXEMPLES / f).exists()]
    if not dispo:
        st.warning("Aucun exemple trouvé dans le dossier examples.")
    else:
        choix = st.selectbox(
            "Exemple",
            dispo,
            format_func=lambda f: f"{FICHIERS[f][0]} (classe réelle : {FICHIERS[f][1]})",
        )
        payload = json.loads((EXEMPLES / choix).read_text(encoding="utf-8"))
        reelle = FICHIERS[choix][1]
elif mode == "Téléverser un fichier JSON":
    fichier = st.file_uploader("Fichier JSON (186 variables)", type="json")
    if fichier is not None:
        try:
            payload = json.load(fichier)
        except ValueError:
            st.error("Fichier JSON invalide.")
else:
    texte = st.text_area("JSON du patient", height=160)
    if texte.strip():
        try:
            payload = json.loads(texte)
        except ValueError:
            st.error("JSON invalide.")

if isinstance(payload, dict):
    st.write(f"{len(payload)} variables chargées.")
    with st.expander("Voir les premières variables"):
        st.json(dict(list(payload.items())[:12]))
elif payload is not None:
    st.error("Le JSON doit être un objet { ... }.")
    payload = None

st.subheader("2. Lancer la prédiction")
if "historique" not in st.session_state:
    st.session_state.historique = []

if st.button("Prédire", type="primary", disabled=payload is None):
    prediction, erreur = predire(url, payload)
    if erreur:
        st.error(erreur)
    else:
        texte = SIGNIFICATION.get(prediction, "classe inconnue")
        (st.error if prediction == "Anormal" else st.success)(
            f"Classe prédite : {prediction} - {texte}"
        )
        if reelle is not None:
            verdict = "identique" if reelle == prediction else "différente"
            st.write(f"Classe réelle de l'exemple : {reelle} ({verdict} à la prédiction).")
        st.session_state.historique.append(
            {"Prédiction": prediction, "Classe réelle": reelle or "-"}
        )

if st.session_state.historique:
    st.subheader("Historique")
    st.table(st.session_state.historique)
