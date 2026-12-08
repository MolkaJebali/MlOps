# Atelier 6 — Conteneurisation avec Docker

## Objectif

Construire une image Docker déployable de l’API FastAPI de prédiction HbA1c,
puis la tester localement. Le flow `cd` de Prefect automatise la construction,
la publication sur Docker Hub et le lancement des conteneurs. Les images
MLflow et Streamlit sont les extensions « Excellence ».

## Contenu

| Fichier | Description |
|---|---|
| `Dockerfile` | Image de l’API FastAPI, construite depuis la racine du dépôt. |
| `requirements-docker.txt` | Dépendances nécessaires à l’API et au chargement du modèle. |
| `Dockerfile.mlflow` | Serveur MLflow avec stockage SQLite et artefacts persistants. |
| `Dockerfile.ui` | Interface Streamlit qui appelle l’API sur le réseau Docker. |
| `app_ui.py` | Interface de test des prédictions. |
| `requirements-ui.txt` | Dépendances de l’interface Streamlit. |
| `examples/` | Exemples JSON facultatifs pour le formulaire Streamlit. |
| `Atelier 6 - Conteneurisation avec Docker.pdf` | Énoncé de l’atelier. |
| `Rendu Atelier 6 - Molka Jebali.docx` | Compte rendu de l’atelier. |

Les images API incluent `Atelier4/model.joblib` et `Atelier4/columns.json`.
Ces fichiers étant générés localement, ils ne sont pas versionnés : il faut les
préparer avant la construction de l’image.

## Préparer le modèle et les exemples

Depuis la racine du dépôt, dans PowerShell :

```powershell
cd Atelier2
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py --train --model-path ..\Atelier4\model.joblib

cd ..\Atelier4
$env:PYTHONPATH = (Resolve-Path ..\Atelier2).Path
python generer_exemples.py ..\Atelier2\diabetic_data.csv
```

Le modèle et les colonnes sont requis pour l’image API. La génération des
exemples est facultative ; pour les inclure dans l’interface :

```powershell
New-Item -ItemType Directory -Force ..\Atelier6\examples | Out-Null
Copy-Item exemple.json,exemple_anormal.json ..\Atelier6\examples\
```

## Construire et tester l’image API

Revenir à la racine du dépôt après la préparation :

```powershell
cd ..
docker build -f Atelier6\Dockerfile -t molka_jebali_4das_i9_mlops .
docker run --rm -p 8000:8000 molka_jebali_4das_i9_mlops
```

L’API est disponible à `http://localhost:8000/docs`. Laisser le conteneur actif
et lancer, dans un second terminal à la racine du dépôt, une requête de test
avec un exemple JSON généré à l’étape précédente :

```powershell
curl.exe -X POST http://localhost:8000/predict `
  -H "Content-Type: application/json" `
  --data-binary "@Atelier6\examples\exemple.json"
```

La construction échoue explicitement si le modèle ou le fichier des colonnes
n’a pas été généré. Reconstruire l’image après chaque nouvel entraînement pour
embarquer le modèle mis à jour.

## Extensions Excellence

### Serveur MLflow

Construire et lancer le serveur avec un volume persistant :

```powershell
docker build -f Atelier6\Dockerfile.mlflow -t molka_jebali_4das_i9_mlops_mlflow Atelier6
docker volume create mlflow_data
docker run --rm --name mlflow_server -p 5000:5000 `
  -v mlflow_data:/mlflow molka_jebali_4das_i9_mlops_mlflow
```

L’interface MLflow est disponible à `http://localhost:5000`. Pour que les
entraînements locaux envoient leurs runs et artefacts vers ce serveur, définir
`$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"` avant de lancer le flow
`train`. Le modèle chargé par l’image API reste le fichier `model.joblib`
exporté dans `Atelier4` ; le serveur MLflow conserve séparément les runs et
artefacts enregistrés.

### Interface Streamlit

Construire l’image depuis le dossier Atelier 6. L’API et l’interface doivent
être sur le même réseau Docker :

```powershell
docker build -f Atelier6\Dockerfile.ui -t molka_jebali_4das_i9_mlops_ui Atelier6
docker network create mlops_net
docker run -d --name api_hba1c --network mlops_net -p 8000:8000 molka_jebali_4das_i9_mlops
docker run --rm --name interface_web --network mlops_net `
  -e API_URL=http://api_hba1c:8000/predict -p 8501:8501 `
  molka_jebali_4das_i9_mlops_ui
```

Ouvrir `http://localhost:8501`. Si aucun exemple n’a été copié dans `examples`,
l’interface accepte tout de même un fichier JSON ou du JSON collé.

## Flow Prefect et publication Docker Hub

Le flow `cd` du fichier `Atelier3/pipeline_prefect.py` construit les trois
images depuis les bons contextes, les publie sur Docker Hub, puis lance les
conteneurs sur le réseau `mlops_net`. Après avoir généré le modèle et les
colonnes, se connecter à Docker Hub et définir le nom du compte :

```powershell
docker login
$env:DOCKERHUB_USER = "votre_identifiant"
cd Atelier2
$env:PYTHONPATH = (Get-Location).Path
python ..\Atelier3\pipeline_prefect.py --flow cd
```

Le nom des images est configuré dans `Atelier3/pipeline_prefect.py`. Le flow
`cd` supprime les anciens conteneurs portant les mêmes noms avant de les
relancer. Ne publiez pas de mot de passe ou de jeton Docker Hub dans le dépôt ;
`docker login` stocke les identifiants dans la configuration Docker locale.

## Limites

Cette conteneurisation est un exercice pédagogique. Les artefacts de modèle
générés ne sont pas inclus dans le dépôt, et l’image API doit être reconstruite
pour intégrer un nouveau modèle. Les conteneurs, volumes et images Docker
doivent être gérés selon les besoins de l’environnement local. L’API et ses
prédictions ne sont pas destinées à un usage clinique.
