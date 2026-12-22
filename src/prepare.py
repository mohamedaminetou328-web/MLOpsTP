# src/prepare.py
# Étape 1 du pipeline : préparation des données
import yaml
import pandas as pd
from pathlib import Path
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

# --- Lecture des paramètres (section "prepare" de params.yaml) ---
with open("params.yaml", "r") as f:
    params = yaml.safe_load(f)["prepare"]

# --- Chargement du dataset (intégré à scikit-learn, as_frame=True -> DataFrame pandas) ---
dataset = load_breast_cancer(as_frame=True)
df = dataset.frame                    # 30 variables + colonne "target"

# --- Séparation variables explicatives (X) / cible (y) ---
X = df.drop(columns=["target"])
y = df["target"]

# --- Découpage train/test ; stratify=y conserve la proportion des classes ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=params["test_size"],
    random_state=params["random_state"],
    stratify=y,
)

# --- Sauvegarde des données préparées (le dossier est créé s'il n'existe pas) ---
Path("data/processed").mkdir(parents=True, exist_ok=True)

train = X_train.copy()
train["target"] = y_train
test = X_test.copy()
test["target"] = y_test

train.to_csv("data/processed/train.csv", index=False)
test.to_csv("data/processed/test.csv", index=False)

print("Préparation terminée.")
