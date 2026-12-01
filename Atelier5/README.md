# Atelier 5 — Suivi des expériences avec MLflow

## Objectif

Ajouter MLflow au projet afin de suivre les entraînements, comparer leurs
paramètres et leurs métriques, enregistrer les modèles et consulter les
résultats dans une interface web.

## Contenu

| Fichier ou module | Description |
|---|---|
| `Atelier 5 - Introduction à Mlflow.pdf` | Énoncé de l’atelier. |
| `Rendu Atelier 5 - Molka Jebali.docx` | Compte rendu de l’intégration et des expérimentations. |
| `Atelier2/model_pipeline.py` | Configuration MLflow et enregistrement des runs, métriques, modèles et artefacts. |
| `Atelier3/pipeline_prefect.py` | Tasks et flows Prefect qui déclenchent le suivi et l’interface MLflow. |

## Données suivies

Le backend de suivi est une base SQLite locale, `Atelier2/mlflow.db`, et
l’expérience s’appelle `hba1c_prediction`. Chaque run consigne notamment la
graine aléatoire, les tailles des jeux, le nombre de caractéristiques, les
hyperparamètres des deux étages CatBoost et les métriques calculées sur le jeu
de test.

Le modèle est enregistré dans le Model Registry sous
`hba1c_two_stage_catboost`. Le code ajoute également le rapport de
classification aux artefacts du run et ajoute `columns.json` s’il est présent
à côté de `model_pipeline.py` dans `Atelier2`.

## Installation et exécution

Les commandes ci-dessous sont à lancer depuis la racine du dépôt. Elles
utilisent l’environnement de l’Atelier 2 ; Prefect est installé séparément,
car il n’est pas encore listé dans `Atelier2/requirements.txt`.

### Windows PowerShell

```powershell
cd Atelier2
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install prefect
$env:PYTHONPATH = (Get-Location).Path
python ..\Atelier3\pipeline_prefect.py --flow train
```

Le flow `train` entraîne et sauvegarde le modèle, puis enregistre le run dans
MLflow. Pour démarrer l’interface, ouvrir un second terminal, activer le même
environnement et exécuter :

```powershell
cd Atelier2
.\.venv\Scripts\Activate.ps1
$env:PYTHONPATH = (Get-Location).Path
python ..\Atelier3\pipeline_prefect.py --flow mlflow
```

### Linux ou WSL

```bash
cd Atelier2
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install prefect
export PYTHONPATH="$PWD"
python ../Atelier3/pipeline_prefect.py --flow train
```

Dans un second terminal, activer le même environnement et lancer
`python ../Atelier3/pipeline_prefect.py --flow mlflow`. L’interface est
accessible à `http://127.0.0.1:5000`.

## Flows concernés

- `train` enregistre le modèle puis son run MLflow.
- `all` enregistre également le run après les étapes de contrôle, entraînement
  et évaluation ; les dépendances et chemins de l’Atelier 3 restent à unifier
  pour une exécution reproductible depuis un clone vierge.
- `mlflow` démarre l’interface web, qui reste active jusqu’à son interruption.

Le rendu décrit une exécution avec MLflow 3.18.0. La dépendance ajoutée à
`requirements.txt` n’est pas verrouillée sur une version précise.

## État et limites

La base SQLite, les runs, le registre et les artefacts sont générés localement
et ne sont pas fournis dans le dépôt. Le suivi MLflow documente les
expérimentations ; il ne rend pas à lui seul le pipeline autonome ni le modèle
apte à un usage clinique. Les performances décrites dans les rendus restent
des résultats pédagogiques, à valider sur des données distinctes.
