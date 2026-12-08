# Image de l'API de prédiction HbA1c (Atelier 6)
# Construire depuis la racine du dépôt pour accéder aux fichiers des ateliers 2 et 4.
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# libgomp1 : bibliothèque OpenMP utilisée par CatBoost / scikit-learn
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dépendances d'abord : cette couche reste en cache tant que le fichier ne change pas
COPY Atelier6/requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# Code de l'API et artefacts du modèle générés localement avant le build
COPY Atelier4/app.py ./app.py
COPY Atelier2/model_pipeline.py ./model_pipeline.py
COPY Atelier4/model.joblib Atelier4/columns.json ./

# Utilisateur sans droits administrateur
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
