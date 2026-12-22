# ml-reproducible-pipeline

Pipeline ML reproductible (Git + DVC) : classification du dataset Breast Cancer Wisconsin
avec une régression logistique normalisée.

## Structure
- `src/prepare.py`  : charge le dataset et crée `data/processed/train.csv` et `test.csv`
- `src/train.py`    : entraîne le modèle -> `models/model.joblib`
- `src/evaluate.py` : évalue le modèle  -> `reports/metrics.json`
- `params.yaml`     : tous les paramètres de l'expérience
- `dvc.yaml`        : définition du pipeline (étapes, dépendances, sorties)

## Utilisation
```bash
pip install -r requirements.txt
git init && dvc init
dvc repro          # exécute les étapes nécessaires
dvc dag            # visualise le graphe du pipeline
dvc metrics show   # affiche les métriques
```
