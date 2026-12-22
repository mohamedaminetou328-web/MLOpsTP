# src/train.py
# Étape 2 du pipeline : entraînement du modèle
import yaml
import pandas as pd
import joblib
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# --- Lecture des paramètres (section "train") ---
with open("params.yaml", "r") as f:
    params = yaml.safe_load(f)["train"]

# --- Chargement des données d'entraînement produites par prepare.py ---
df = pd.read_csv("data/processed/train.csv")
X = df.drop(columns=["target"])
y = df["target"]

# --- Modèle : normalisation + régression logistique, enchaînées dans un Pipeline ---
model = Pipeline([
    ("scaler", StandardScaler()),                 # centre/réduit chaque variable
    ("classifier", LogisticRegression(
        C=params["C"],
        max_iter=params["max_iter"],
        random_state=params["random_state"],
    )),
])

# --- Entraînement ---
model.fit(X, y)

# --- Sauvegarde du modèle entraîné ---
Path("models").mkdir(exist_ok=True)
joblib.dump(model, "models/model.joblib")

print("Entraînement terminé.")
