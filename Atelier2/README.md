# Atelier 2 — Modularisation du pipeline de machine learning

## Objectif

Transformer le prototype d’analyse du projet « Alerte de suivi glycémique » en
un pipeline Python modulaire, réutilisable et exécutable en ligne de commande.
La cible étudiée est la catégorie du résultat HbA1c (`A1Cresult`).

## Contenu

| Fichier | Description |
|---|---|
| `main.py` | Interface CLI permettant de préparer les données, d’entraîner le modèle et de l’évaluer. |
| `model_pipeline.py` | Prétraitement, entraînement, évaluation, persistance du modèle et suivi des runs avec MLflow. |
| `diabetic_data.csv` | Jeu de données utilisé par défaut par le pipeline. |
| `IDS_mapping.csv` | Fichier de référence fourni avec les données. |
| `requirements.txt` | Dépendances Python des ateliers 2, 4 et 5 ; les versions ne sont pas verrouillées. |
| `Atelier 2 - Modularistaion du Code(1).pdf` | Énoncé de l’atelier. |
| `Rendu Atelier 2 — Molka Jebali.docx` | Compte rendu, résultats et décisions méthodologiques. |

## Pipeline et modèle

Le prétraitement regroupe les résultats `>7` et `>8` sous la classe `Anormal`,
conserve `Norm` et `None`, dédoublonne les observations par patient, traite
plusieurs valeurs manquantes, regroupe les diagnostics et construit des
variables dérivées.

Le modèle documenté dans le rendu est un CatBoost à deux étages : le premier
estime si un test HbA1c a été réalisé ; le second distingue les résultats
anormaux des résultats normaux parmi les tests réalisés. Le découpage rapporté
est stratifié à 80/20, avec une graine fixée à 42.

## Installation et exécution

Depuis ce dossier, créer et activer un environnement virtuel, puis installer
les dépendances :

```bash
python -m venv .venv
```

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# Linux / WSL
source .venv/bin/activate
```

```bash
python -m pip install -r requirements.txt
python main.py --prepare
```

Commandes principales :

```bash
python main.py --train
python main.py --evaluate
python main.py --train --evaluate
python main.py --all
```

L’option `--evaluate` recharge par défaut `model.joblib` ; exécuter d’abord
`--train` ou `--all` si ce fichier n’existe pas. Les chemins des données et du
modèle peuvent être indiqués avec `--data` et `--model-path`.

## Suivi MLflow

L’Atelier 5 ajoute `configure_mlflow()` et `log_run_mlflow()` dans
`model_pipeline.py`. Le suivi est déclenché par les flows Prefect de l’Atelier
3 ; il n’est pas appelé par les commandes CLI de `main.py`. La configuration
utilise un backend SQLite local et l’expérience `hba1c_prediction`. Voir
[Atelier5/README.md](../Atelier5/README.md) pour l’installation et les
commandes Prefect/MLflow.

## État et limites

Les résultats chiffrés sont consignés dans le compte rendu et ne sont pas
recalculés par ce document. Les dépendances ne sont pas figées. De plus,
certains prétraitements sont ajustés avant le découpage entraînement/test, ce
qui peut introduire une fuite d’information dans l’évaluation ; ce point reste
à corriger dans la suite du projet.

La classe `None` signifie que le test n’a pas été réalisé ou que son résultat
n’est pas renseigné ; elle ne signifie pas que le patient est en bonne santé.
Ce travail est un prototype pédagogique et ne doit pas être utilisé pour le
diagnostic ou la prise en charge médicale.
