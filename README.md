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
3. commencer l'orchestration, les tests et la planification avec Prefect.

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
└── Atelier3/
    ├── README.md
    ├── pipeline_prefect.py
    ├── deploiement_prefect.py
    ├── test_model_pipeline.py
    └── Rendu Atelier 3 — Molka Jebali.docx
```

- **Atelier 1** documente la préparation initiale d'un environnement Python
  sous WSL/Ubuntu.
- **Atelier 2** contient le pipeline de données et de modélisation, son
  interface CLI, le jeu de données et les dépendances de base.
- **Atelier 3** contient une première orchestration Prefect, un script de
  déploiement et des tests.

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
Le script prévoit les flows `all`, `train`, `evaluate` et `code`. Le script de
déploiement enregistre des exécutions planifiées auprès d'un serveur Prefect.

**Cette partie n'est pas encore intégrée de manière autonome à l'arborescence
du dépôt.** Les scripts d'orchestration importent `main` et les fonctions du
pipeline, qui résident dans `Atelier2`, tandis que les tâches de qualité et de
test utilisent des chemins relatifs à `Atelier3`. En outre, le fichier
`Atelier2/requirements.txt` ne déclare que les dépendances de modélisation ;
Prefect, pytest, Black, Flake8 et Bandit sont nécessaires aux travaux de
l'Atelier 3, mais ne figurent pas dans ce fichier. Les instructions et rendus
d'atelier décrivent l'environnement utilisé pendant les exercices ; une
procédure d'installation unifiée reste à établir avant de considérer ces flows
reproductibles depuis un clone vierge.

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
