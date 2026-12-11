import json
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

from data import FEATURES

MODEL_NAME = "loan-default-model"
MODEL_ALIAS = "champion"
OUT_DIR = Path("model_artifact")

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))


def main() -> None:
    """Fetch the champion model from MLflow and export it with metadata."""
    client = MlflowClient()
    mv = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, OUT_DIR / "model.joblib")

    meta = {
        "name": MODEL_NAME,
        "version": mv.version,
        "run_id": mv.run_id,
        "features": FEATURES,
        "low_threshold": 0.20,  # from Day 2 cost analysis; edit to match yours
        "high_threshold": 0.50,
    }
    (OUT_DIR / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"Exported {MODEL_NAME} version {mv.version}")


if __name__ == "__main__":
    main()
