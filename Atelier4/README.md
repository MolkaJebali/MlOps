# Atelier 4 — Exposition du modèle avec FastAPI

## Objectif

Exposer le modèle de prédiction HbA1c entraîné à l’Atelier 2 au moyen d’une
API REST. Le point d’entrée `POST /predict` reçoit les caractéristiques d’un
patient et renvoie la classe prédite.

## Contenu

| Fichier | Description |
|---|---|
| `app.py` | Application FastAPI et endpoint `POST /predict`. |
| `generer_exemples.py` | Prépare les colonnes attendues par le modèle et génère des requêtes JSON d’exemple. |
| `Atelier 4 - Exposition des fonctions via FastApi.pdf` | Énoncé de l’atelier. |
| `Rendu Atelier 4 - Molka Jebali.docx` | Compte rendu de l’atelier. |

## Préparation et lancement

Le modèle et ses colonnes doivent être générés avant de démarrer l’API. Les
commandes suivantes sont à exécuter depuis la racine du dépôt dans PowerShell :

```powershell
cd Atelier2
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py --train --model-path ..\Atelier4\model.joblib

cd ..\Atelier4
$env:PYTHONPATH = (Resolve-Path ..\Atelier2).Path
python generer_exemples.py ..\Atelier2\diabetic_data.csv
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Sous Linux ou WSL, utiliser les commandes équivalentes :

```bash
cd Atelier2
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py --train --model-path ../Atelier4/model.joblib

cd ../Atelier4
export PYTHONPATH="$(cd ../Atelier2 && pwd)"
python generer_exemples.py ../Atelier2/diabetic_data.csv
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

La génération crée `columns.json`, `exemple.json` et
`exemple_anormal.json` dans `Atelier4`. Le serveur expose l’interface
interactive à `http://127.0.0.1:8000/docs`.

## Tester une prédiction

Envoyer à `POST http://127.0.0.1:8000/predict` un objet JSON contenant les
caractéristiques produites par le pipeline de l’Atelier 2. Par exemple, depuis
`Atelier4` :

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d @exemple.json
```

La réponse contient la classe prédite, par exemple `{"prediction":"Norm"}`.
Les noms et valeurs des champs doivent correspondre aux caractéristiques
attendues par le modèle ; `exemple.json` fournit une requête de référence.

## État et limites

Le fichier `model.joblib` est généré localement et n’est pas inclus dans le
dépôt. L’API ne peut pas effectuer de prédiction tant que ce modèle n’a pas été
entraîné et enregistré dans `Atelier4`. `columns.json` est également généré
localement ; s’il est présent, l’API l’utilise pour vérifier et ordonner les
champs entrants.

Ce travail est un prototype pédagogique. Il ne constitue pas un service de
production ni un outil de diagnostic ou d’aide à la décision médicale.
