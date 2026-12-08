"""
pipeline_prefect.py — Orchestration du pipeline ML avec Prefect (Atelier 3)

Projet : Alerte Suivi Glycémique (prédiction de A1Cresult)

Lancement :
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow train
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow api
    python pipeline_prefect.py --flow mlflow
    python pipeline_prefect.py --flow cd
"""

import argparse
import os
import subprocess  # nosec B404
import sys
from pathlib import Path

from prefect import flow, task

# Les fonctions sont appelées via main.py (qui les importe de model_pipeline.py)
from main import (
    DEFAULT_CSV,
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

# Suivi MLflow (Atelier 5) : importé directement de model_pipeline.py
from model_pipeline import MLFLOW_TRACKING_URI, log_run_mlflow

BASE_DIR = Path(__file__).resolve().parent
REPO_DIR = BASE_DIR.parent
MODEL_PATH = "model.joblib"

# Paramètres du serveur de l'API (Atelier 4)
API_HOST = "0.0.0.0"  # nosec B104
API_PORT = "8000"

# Paramètres de l'interface MLflow (Atelier 5)
MLFLOW_HOST = "0.0.0.0"  # nosec B104
MLFLOW_PORT = "5000"

# Seuls ces fichiers sont analysés (sinon qualité/sécurité scannent tout le venv)
FICHIERS = ["model_pipeline.py", "main.py", "pipeline_prefect.py", "app.py"]


def run(cmd, tolerant=False, cwd=None):
    """Exécute une commande ; lève une erreur si elle échoue (sauf tolerant)."""
    print(f"$ {' '.join(cmd)}")
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd)  # nosec B603
    print(res.stdout)
    if res.stderr:
        print(res.stderr)
    if res.returncode != 0 and not tolerant:
        raise RuntimeError(f"Échec ({res.returncode}) : {' '.join(cmd)}")


# ----------------------------- TASKS (2.1) -----------------------------
@task(name="Installer les dépendances")
def installer_dependances():
    run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


@task(name="Préparation des données")
def preparer_donnees(csv_path=DEFAULT_CSV):
    return prepare_data(csv_path)  # X_train, X_test, y_train, y_test


@task(name="Entraînement du modèle")
def entrainer_modele(X_train, y_train):
    return train_model(X_train, y_train)


@task(name="Sauvegarder le modèle")
def sauvegarder_modele(model, path=MODEL_PATH):
    return save_model(model, path)


@task(name="Charger le modèle")
def charger_modele(path=MODEL_PATH):
    return load_model(path)


@task(name="Évaluer le modèle")
def evaluer_modele(model, X_test, y_test):
    return evaluate_model(model, X_test, y_test)


# ----------------------- TASK API (Atelier 4) -----------------------
@task(name="Lancer l'API FastAPI")
def lancer_api():
    # run() n'est pas utilisé ici : il attend la fin de la commande, alors que
    # le serveur Uvicorn tourne en continu jusqu'à Ctrl+C.
    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--host",
            API_HOST,
            "--port",
            API_PORT,
        ],
        check=True,
        cwd=BASE_DIR,
    )


# ----------------------- TASKS MLflow (Atelier 5) -----------------------
@task(name="Suivi MLflow")
def suivre_mlflow(model, X_train, X_test, y_test):
    # enregistre paramètres, métriques, modèle et artefacts dans MLflow
    return log_run_mlflow(model, X_train, X_test, y_test)


@task(name="Lancer l'interface MLflow")
def lancer_mlflow_ui():
    # Comme lancer_api : le serveur tourne en continu jusqu'à Ctrl+C.
    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "mlflow",
            "ui",
            "--backend-store-uri",
            MLFLOW_TRACKING_URI,
            "--host",
            MLFLOW_HOST,
            "--port",
            MLFLOW_PORT,
        ],
        check=True,
        cwd=BASE_DIR,
    )


# ----------------------- TASKS Docker (Atelier 6) -----------------------
@task(name="Construire l'image Docker", task_run_name="Construire {image}")
def construire_image(
    image="molka_jebali_4das_i9_mlops",
    dockerfile="Dockerfile",
    contexte=".",
):
    run(["docker", "build", "-f", dockerfile, "-t", image, contexte], cwd=REPO_DIR)


@task(name="Pousser l'image sur Docker Hub", task_run_name="Pousser {image}")
def pousser_image(image="molka_jebali_4das_i9_mlops"):
    user = os.environ.get("DOCKERHUB_USER")
    if not user:
        raise RuntimeError("Définir DOCKERHUB_USER (nom d'utilisateur Docker Hub)")
    cible = f"{user}/{image}:latest"
    run(["docker", "tag", image, cible])
    run(["docker", "push", cible])


@task(name="Lancer le conteneur Docker", task_run_name="Lancer {nom}")
def lancer_conteneur(
    image="molka_jebali_4das_i9_mlops",
    nom="api_hba1c",
    ports="8000:8000",
    volume=None,
    env=None,
):
    run(["docker", "rm", "-f", nom], tolerant=True)
    cmd = ["docker", "run", "-d", "--name", nom, "--network", "mlops_net", "-p", ports]
    if volume:
        cmd += ["-v", volume]
    if env:
        cmd += ["-e", env]
    run(cmd + [image])


@task(name="Créer le réseau Docker")
def creer_reseau(nom="mlops_net"):
    run(["docker", "network", "create", nom], tolerant=True)


# ----------------------- TASKS code (étape 4) -----------------------
@task(name="Formatage du code (black)")
def formater_code():
    run([sys.executable, "-m", "black", *FICHIERS])


@task(name="Qualité du code (flake8)")
def qualite_code():
    # tolerant : on affiche les avertissements sans bloquer le pipeline
    run(
        [sys.executable, "-m", "flake8", "--max-line-length=100", *FICHIERS],
        tolerant=True,
    )


@task(name="Sécurité du code (bandit)")
def securite_code():
    run([sys.executable, "-m", "bandit", "-q", *FICHIERS], tolerant=True)


@task(name="Tests unitaires (pytest)")
def tests_unitaires():
    run([sys.executable, "-m", "pytest", "-q", "test_model_pipeline.py"])


# ----------------------------- FLOWS (2.2 + étape 4) -----------------------------
@flow(name="code")
def flow_code():
    formater_code()
    qualite_code()
    securite_code()
    tests_unitaires()


@flow(name="train")
def flow_train():
    X_train, X_test, y_train, y_test = preparer_donnees()
    model = entrainer_modele(X_train, y_train)
    sauvegarder_modele(model)  # nécessaire pour que le flow evaluate puisse le recharger
    suivre_mlflow(model, X_train, X_test, y_test)  # Atelier 5


@flow(name="evaluate")
def flow_evaluate():
    # les données de test sont recalculées (même random_state=42 -> même découpage)
    X_train, X_test, y_train, y_test = preparer_donnees()
    model = charger_modele()
    evaluer_modele(model, X_test, y_test)


@flow(name="api")
def flow_api():
    lancer_api()  # démarre l'API ; non inclus dans flow_all car il ne se termine pas


@flow(name="mlflow")
def flow_mlflow():
    lancer_mlflow_ui()  # démarre l'interface MLflow ; non inclus dans flow_all (continu)


@flow(name="cd")
def flow_cd():
    construire_image("molka_jebali_4das_i9_mlops", "Atelier6/Dockerfile")
    construire_image(
        "molka_jebali_4das_i9_mlops_mlflow",
        "Atelier6/Dockerfile.mlflow",
        "Atelier6",
    )
    construire_image(
        "molka_jebali_4das_i9_mlops_ui",
        "Atelier6/Dockerfile.ui",
        "Atelier6",
    )
    pousser_image("molka_jebali_4das_i9_mlops")
    pousser_image("molka_jebali_4das_i9_mlops_mlflow")
    pousser_image("molka_jebali_4das_i9_mlops_ui")
    creer_reseau()
    lancer_conteneur("molka_jebali_4das_i9_mlops", "api_hba1c", "8000:8000")
    lancer_conteneur(
        "molka_jebali_4das_i9_mlops_mlflow",
        "mlflow_server",
        "5000:5000",
        volume="mlflow_data:/mlflow",
    )
    lancer_conteneur(
        "molka_jebali_4das_i9_mlops_ui",
        "interface_web",
        "8501:8501",
        env="API_URL=http://api_hba1c:8000/predict",
    )


@flow(name="all")
def flow_all():
    installer_dependances()
    flow_code()  # étape 4 : avant la préparation des données
    X_train, X_test, y_train, y_test = preparer_donnees()
    model = entrainer_modele(X_train, y_train)
    sauvegarder_modele(model)
    evaluer_modele(model, X_test, y_test)
    suivre_mlflow(model, X_train, X_test, y_test)  # Atelier 5


FLOWS = {
    "all": flow_all,
    "train": flow_train,
    "entrainement": flow_train,  # alias : l'énoncé utilise les deux noms
    "evaluate": flow_evaluate,
    "code": flow_code,
    "api": flow_api,
    "mlflow": flow_mlflow,
    "cd": flow_cd,
}

# ----------------------------- SCRIPT (2.3) -----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline ML orchestré avec Prefect")
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
