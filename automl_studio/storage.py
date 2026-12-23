"""Save a trained model with what is needed to use it safely on new files."""
from pathlib import Path

import joblib
import pandas as pd


def save(race, path: str | Path) -> None:
    joblib.dump({"model": race.winner, "name": race.winner_name, "task": race.task, "target": race.target,
                 "columns": list(race.x.columns), "metric": race.metric_name, "test_score": race.test_score}, path)


def load(path: str | Path) -> dict:
    """Only open files you created yourself: like every pickle, a model file can run code."""
    return joblib.load(path)


def predict(bundle: dict, table: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in bundle["columns"] if c not in table]
    if missing:
        raise ValueError(f"The file has no column called: {', '.join(missing)}")
    x, model = table[bundle["columns"]], bundle["model"]
    out = table.copy()
    out[f"predicted_{bundle['target']}"] = model.predict(x)
    if hasattr(model, "predict_proba"):
        out["confidence"] = model.predict_proba(x).max(axis=1).round(3)
    return out
