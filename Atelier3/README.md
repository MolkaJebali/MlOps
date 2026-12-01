# Atelier 3 — Orchestration, tests et déploiement

## Objectif

Poursuivre le pipeline de l’Atelier 2 en organisant ses étapes avec Prefect,
puis documenter les tests, les contrôles de qualité du code et les premières
configurations de déploiement.

## Contenu

| Fichier | Description |
|---|---|
| `pipeline_prefect.py` | Définit les flows `code`, `train`, `evaluate`, `all`, `api` et `mlflow`. |
| `deploiement_prefect.py` | Déclare les déploiements Prefect et leurs planifications. |
| `test_model_pipeline.py` | Regroupe des tests unitaires, fonctionnels et de robustesse, ainsi que des contrôles Flake8 et Bandit. |
| `Atelier 3 - Prefect.pdf` | Énoncé de l’atelier. |
| `Rendu Atelier 3 — Molka Jebali.docx` | Compte rendu de l’orchestration, des tests et du déploiement. |

## Fonctionnement prévu

Les tâches Prefect délèguent la préparation des données, l’entraînement,
l’enregistrement et l’évaluation aux fonctions développées à l’Atelier 2. Le
flow `code` prévoit le formatage Black, l’analyse Flake8, le contrôle Bandit et
les tests pytest. Le flow `all` est conçu pour enchaîner les contrôles et les
étapes de modélisation. Un flow `api` est également déclaré pour lancer
l’application FastAPI de l’Atelier 4. Les flows `train` et `all` appellent
également le suivi MLflow de l’Atelier 5 après l’entraînement.

Le script de déploiement utilise un serveur Prefect et des horaires cron. Les
horaires et leur fuseau doivent être vérifiés avant toute exécution planifiée.

## Dépendances et état d’intégration

En plus des bibliothèques de modélisation, les scripts de cet atelier utilisent
Prefect, Black, Flake8, Bandit et pytest. Ces outils ne sont pas déclarés dans
`Atelier2/requirements.txt` ; ils doivent être ajoutés à un environnement
approprié pour reproduire les exercices. MLflow est déclaré dans ce fichier
pour le suivi ajouté à l’Atelier 5.

**L’atelier reste en cours d’intégration.** Les scripts sont séparés des
modules `main.py` et `model_pipeline.py` de l’Atelier 2, alors que les tâches et
les tests les importent. Les chemins relatifs et la configuration des
dépendances doivent être unifiés avant que les flows et les tests puissent
être exécutés de manière fiable depuis un clone vierge. En particulier,
`pipeline_prefect.py` se trouve dans `Atelier3`, tandis que `app.py` se trouve
dans `Atelier4` ; le flow `api` nécessite donc encore une intégration des
chemins avant de pouvoir être lancé directement depuis Prefect.
Le flow `mlflow` lance l’interface depuis `Atelier3` en utilisant le backend
SQLite défini dans `Atelier2/model_pipeline.py`. Pour les flows qui chargent
les données, le répertoire courant et le chemin des modules doivent aussi
pointer vers `Atelier2`.

## Portée

Ces travaux démontrent une première organisation MLOps à visée pédagogique.
Ils ne constituent pas encore un déploiement de production ni un outil de
décision médicale.
