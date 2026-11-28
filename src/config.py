import os
from pathlib import Path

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

TAGS = {  # type: ignore
    "model": "linear regression",
    "developer": "<your-name>",
    "dataset": f"{COLOR}-taxi",
    "year": YEAR,
    "month": MONTH,
    "features": FEATURES,
    "target": TARGET,
}
