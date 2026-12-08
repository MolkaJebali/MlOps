# Alerte de suivi glycémique — projet MLOps

> **Statut : projet académique en cours de développement.**
> Ce dépôt rassemble les travaux réalisés progressivement dans le cadre
> d'ateliers MLOps. Les résultats et les procédures décrits ci-dessous sont
> ceux consignés dans les rendus disponibles ; l'intégration complète et la
> reproductibilité de bout en bout restent à consolider.

## Présentation

Ce projet explore la mise en œuvre d'un cycle de vie de machine learning autour
de données hospitalières relatives au diabète. Il étudie la prédiction de la
catégorie de résultat du test HbA1c (`A1Cresult`) à partir de caractéristiques
liées aux séjours hospitaliers, aux diagnostics et aux traitements.

Le travail suit une progression pratique :

1. préparer un environnement Python isolé ;
2. transformer un prototype d'analyse en modules réutilisables et en interface
   en ligne de commande ;
3. commencer l'orchestration, les tests et la planification avec Prefect ;
4. exposer le modèle entraîné au moyen d'une API REST FastAPI ;
5. suivre les entraînements, métriques et modèles avec MLflow ;
6. conteneuriser l'API et les services associés avec Docker.

Il s'agit d'un **prototype pédagogique**, et non d'un outil de diagnostic ou
d'aide à la décision médicale.

## Problème étudié et approche

La variable cible est ramenée à trois catégories :

| Catégorie | Interprétation dans le jeu de données |
|---|---|
| `None` | résultat HbA1c non renseigné / test non réalisé |
| `Norm` | résultat classé normal |
| `Anormal` | résultats `>7` et `>8` regroupés |

Le pipeline de l'Atelier 2 dédoublonne les observations par patient, traite
plusieurs valeurs manquantes, regroupe les codes diagnostiques, encode les
variables et construit des caractéristiques dérivées. Le modèle retenu dans le
rendu est un classifieur CatBoost à deux étages : il estime d'abord si le test a
été réalisé, puis distingue un résultat anormal d'un résultat normal parmi les
tests réalisés. Les deux étages utilisent des poids de classes équilibrés.

Le découpage rapporté est stratifié, avec 80 % des données pour l'entraînement,
20 % pour le test et une graine aléatoire fixée à 42.

## Résultats rapportés

Les rendus des Ateliers 2 et 3 indiquent les résultats suivants sur le jeu de
test :

| Mesure | Valeur rapportée |
|---|---:|
| Accuracy | 0,749 |
| Balanced accuracy | 0,503 |
| F1 macro | 0,482 |
| F1 pondéré | 0,765 |
| ROC-AUC (OvR, macro) | 0,767 |

Ces chiffres sont reproduits à titre de **résultats documentés dans les
rendus**, et non comme une nouvelle exécution vérifiée lors de la préparation
de ce README. Les performances sont inégales selon les classes : le rendu
rapporte un F1 de 0,860 pour `None`, 0,400 pour `Anormal` et 0,185 pour `Norm`.
L'accuracy seule ne suffit donc pas à caractériser ce modèle.

## Organisation du dépôt

```text
Mlops/
├── .dockerignore
├── Atelier1/
│   ├── README.md
│   ├── Atelier 1 - Installation de l'environment.pdf
│   └── Rendu Atelier1 - Molka Jebali.docx
├── Atelier2/
│   ├── README.md
│   ├── diabetic_data.csv
│   ├── IDS_mapping.csv
│   ├── main.py
│   ├── model_pipeline.py
│   ├── requirements.txt
│   └── Rendu Atelier 2 — Molka Jebali.docx
├── Atelier3/
│   ├── README.md
│   ├── pipeline_prefect.py
│   ├── deploiement_prefect.py
│   ├── test_model_pipeline.py
│   └── Rendu Atelier 3 — Molka Jebali.docx
├── Atelier4/
│   ├── README.md
│   ├── app.py
│   ├── generer_exemples.py
│   ├── Atelier 4 - Exposition des fonctions via FastApi.pdf
│   └── Rendu Atelier 4 - Molka Jebali.docx
├── Atelier5/
│   ├── README.md
│   ├── Atelier 5 - Introduction à Mlflow.pdf
│   └── Rendu Atelier 5 - Molka Jebali.docx
└── Atelier6/
    ├── README.md
    ├── Dockerfile
    ├── Dockerfile.mlflow
    ├── Dockerfile.ui
    ├── .dockerignore
    ├── app_ui.py
    ├── requirements-docker.txt
    ├── requirements-ui.txt
    ├── examples/
    ├── Atelier 6 - Conteneurisation avec Docker.pdf
    └── Rendu Atelier 6 - Molka Jebali.docx
```

- **Atelier 1** documente la préparation initiale d'un environnement Python
  sous WSL/Ubuntu.
- **Atelier 2** contient le pipeline de données et de modélisation, son
  interface CLI, le jeu de données et les dépendances de base.
- **Atelier 3** contient une première orchestration Prefect, un script de
  déploiement et des tests. Son flow `api` est déclaré, mais l'intégration des
  chemins entre les dossiers Atelier 3 et Atelier 4 reste à finaliser.
- **Atelier 4** expose le modèle avec FastAPI et fournit un script de génération
  des colonnes et des exemples de requêtes.
- **Atelier 5** ajoute le suivi des expériences et l’enregistrement des modèles
  avec MLflow, orchestrés par Prefect.
- **Atelier 6** ajoute des images Docker pour l’API FastAPI, le serveur MLflow
  et l’interface Streamlit. Le flow Prefect `cd` automatise leur construction,
  leur publication et le lancement des conteneurs.

Les fichiers PDF fournis sont les énoncés des ateliers. Les rendus détaillent
les étapes, les commandes et les observations associées.

## Installation et utilisation — Atelier 2

Les commandes suivantes sont à exécuter depuis `Atelier2`, où se trouvent le
code, le fichier de dépendances et le CSV attendu par défaut.

```bash
cd Atelier2
python -m venv .venv
```

Activation de l'environnement :

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# Linux / WSL
source .venv/bin/activate
```

Installation des dépendances de base et préparation des données :

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py --prepare
```

Autres commandes disponibles :

```bash
python main.py --train
python main.py --evaluate
python main.py --train --evaluate
python main.py --all
```

`--evaluate` recharge le modèle indiqué par `--model-path` (par défaut
`model.joblib`) ; il faut donc avoir préalablement entraîné et sauvegardé ce
modèle. Le chemin des données et celui du modèle peuvent être précisés :

```bash
python main.py --all --data diabetic_data.csv --model-path model.joblib
```

L'entraînement CatBoost peut prendre du temps. Le fichier du modèle généré
n'est pas une donnée source et peut être recréé avec `--train` ou `--all`.

## Atelier 3 : orchestration et tests

L'Atelier 3 amorce l'utilisation de Prefect pour organiser les étapes
d'installation, de contrôle du code, de test, d'entraînement et d'évaluation.
Le script prévoit les flows `all`, `train`, `evaluate`, `code`, `api`, `mlflow`
et `cd`. Les flows `train` et `all` enregistrent aussi leurs runs dans MLflow ;
le flow `mlflow` démarre l'interface web et `cd` orchestre la conteneurisation.
Le script de déploiement enregistre
des exécutions planifiées auprès d'un serveur Prefect.

**Cette partie n'est pas encore intégrée de manière autonome à l'arborescence
du dépôt.** Les scripts d'orchestration importent `main` et les fonctions du
pipeline, qui résident dans `Atelier2`, tandis que les tâches de qualité et de
test utilisent des chemins relatifs à `Atelier3`. En outre, le fichier
`Atelier2/requirements.txt` déclare les dépendances de modélisation, FastAPI,
Uvicorn, httpx et MLflow. Prefect, pytest, Black, Flake8 et Bandit, nécessaires
aux travaux de l'Atelier 3, n'y figurent pas. Le flow `api` lance Uvicorn
depuis `Atelier3` alors que `app.py` se trouve dans `Atelier4`. L'intégration
des chemins reste donc à finaliser avant de considérer tous les flows
reproductibles depuis un clone vierge.

## Atelier 4 : API de prédiction FastAPI

L'Atelier 4 ajoute `POST /predict`, qui reçoit les caractéristiques d'une
observation et renvoie la classe HbA1c prédite. Le modèle et les colonnes
attendues sont générés localement : le modèle est entraîné depuis `Atelier2`
puis enregistré dans `Atelier4/model.joblib`, et
`Atelier4/generer_exemples.py` prépare `columns.json` ainsi que des requêtes
JSON d'exemple.

Les étapes détaillées, les commandes PowerShell et Linux/WSL ainsi qu'un
exemple d'appel sont présentés dans [Atelier4/README.md](Atelier4/README.md).
L'interface interactive FastAPI est accessible sur `/docs` lorsque le serveur
est démarré. L'API est un prototype pédagogique et ne doit pas être utilisée
pour une décision clinique.

## Atelier 5 : suivi des expériences avec MLflow

L'Atelier 5 configure un backend SQLite local (`Atelier2/mlflow.db`) et
l'expérience `hba1c_prediction`. Après l'entraînement, les flows Prefect
enregistrent les paramètres des deux étages CatBoost, les métriques du jeu de
test, le modèle `hba1c_two_stage_catboost` et des artefacts de rapport.

Depuis `Atelier2`, installer `requirements.txt` et Prefect, puis définir
`PYTHONPATH` vers ce dossier avant de lancer
`python ..\Atelier3\pipeline_prefect.py --flow train` (PowerShell) ou
`python ../Atelier3/pipeline_prefect.py --flow train` (Linux/WSL). Dans un
second terminal, le flow `mlflow` lance l’interface à
`http://127.0.0.1:5000`. Les étapes complètes sont décrites dans
[Atelier5/README.md](Atelier5/README.md).

## Atelier 6 : conteneurisation avec Docker

L'Atelier 6 fournit une image FastAPI, une image MLflow avec stockage persistant
et une interface Streamlit facultative. Avant de construire l'image API, il
faut générer `Atelier4/model.joblib` et `Atelier4/columns.json` ; ces artefacts
ne sont pas versionnés. Le flow `cd` de Prefect construit et publie les images,
puis lance les conteneurs. Les étapes de préparation, de test local, de
publication Docker Hub et les limites sont décrites dans
[Atelier6/README.md](Atelier6/README.md).

## Limites et prochaines étapes

Le projet étant en évolution, les points suivants restent à traiter :

- unifier l'organisation des modules, des données et des chemins d'exécution
  pour rendre l'orchestration Prefect exécutable depuis un clone propre ;
- déclarer et verrouiller les dépendances nécessaires à chaque atelier, puis
  documenter les versions de Python et des bibliothèques effectivement prises
  en charge ;
- réexaminer le prétraitement : certains transformateurs sont ajustés avant
  le découpage entraînement/test, ce qui peut introduire une fuite
  d'information dans l'évaluation ;
- compléter l'évaluation des classes minoritaires et valider les performances
  sur des données distinctes avant toute interprétation générale ;
- documenter les configurations de déploiement, notamment les horaires et le
  fuseau horaire utilisés par Prefect.

Les données sont déséquilibrées et la catégorie `None` décrit l'absence de
résultat observé, pas un état clinique normal. Les associations apprises ne
permettent pas d'établir une causalité. Aucune utilisation clinique ne doit
être faite sans validation méthodologique, clinique, réglementaire et externe.

## Source des données et référence

Le fichier `diabetic_data.csv` correspond au jeu de données public *Diabetes
130-US Hospitals for Years 1999–2008*. La provenance et les conditions
d'utilisation doivent être vérifiées à partir de la fiche de la source avant
toute redistribution ou réutilisation :

- UCI Machine Learning Repository, [Diabetes 130-US Hospitals for Years
  1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)
- Strack, B. et al. (2014), “Impact of HbA1c Measurement on Hospital
  Readmission Rates: Analysis of 70,000 Clinical Database Patient Records,”
  *BioMed Research International*. [doi:10.1155/2014/781670](https://doi.org/10.1155/2014/781670)

## Cadre académique

Projet réalisé par **Molka Jebali** dans le cadre d'ateliers MLOps à **ESPRIT**.
Le dépôt constitue un travail d'apprentissage en cours ; les résultats
présentés doivent être lus dans le contexte des rendus pédagogiques et des
limites méthodologiques décrites ci-dessus.
