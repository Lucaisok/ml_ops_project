import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

YEAR = 2024
MONTH = 1
COLOR = "green"

# MLflow: values from .env win; the default SQLite store is anchored to the project root.
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI", f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
)
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "green-taxi-monitoring")

FEATURES = ["PULocationID", "DOLocationID", "trip_distance"]
TARGET = "duration"

TEST_SIZE = 0.2
RANDOM_STATE = 42

DEVELOPER = "Luca Tomarelli"
MODEL_NAME = "green-taxi-ride-duration"
PRODUCTION_ALIAS = "production"

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "model.joblib"
REPORTS_DIR = PROJECT_ROOT / "reports"
METRICS_PATH = REPORTS_DIR / "train_metrics.json"

# Every /predict call is appended here as one JSON line; Evidently reads it as "current" data.
PREDICTION_LOG_PATH = Path(
    os.getenv("PREDICTION_LOG_PATH", str(PROJECT_ROOT / "logs" / "predictions.jsonl"))
)

TAGS: dict[str, Any] = {
    "model": "linear regression",
    "developer": DEVELOPER,
    "dataset": f"{COLOR}-taxi",
    "year": YEAR,
    "month": MONTH,
    "features": FEATURES,
    "target": TARGET,
}
