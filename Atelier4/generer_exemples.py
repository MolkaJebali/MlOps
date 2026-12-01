"""Génère columns.json et les JSON d'exemple pour tester POST /predict (Atelier 4).

Usage : python generer_exemples.py [chemin_du_csv]
"""

import json
import sys

from model_pipeline import prepare_data

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "diabetic_data.csv"


def exporter(X_test, y_test, i, nom):
    """Écrit la ligne i de X_test dans un fichier JSON et affiche sa classe réelle."""
    row = json.loads(X_test.iloc[[i]].to_json(orient="records"))[0]
    with open(nom, "w", encoding="utf-8") as f:
        json.dump(row, f, indent=2)
    print(nom, "-> classe réelle :", y_test.iloc[i])


def main():
    X_train, X_test, y_train, y_test = prepare_data(CSV_PATH)

    with open("columns.json", "w", encoding="utf-8") as f:
        json.dump(list(X_test.columns), f)

    exporter(X_test, y_test, 0, "exemple.json")
    i = (y_test == "Anormal").to_numpy().nonzero()[0][0]
    exporter(X_test, y_test, i, "exemple_anormal.json")
    print("Nombre de colonnes :", X_test.shape[1])


if __name__ == "__main__":
    main()
