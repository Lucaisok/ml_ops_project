"""Train the ride-duration model, log it to MLflow and promote it if it beats production.

Run with: uv run python -m src.train
"""

import json
from typing import Any, cast

import joblib  # pyright: ignore[reportMissingTypeStubs]
import mlflow
import mlflow.sklearn as mlflow_sklearn
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.pipeline import Pipeline, make_pipeline  # pyright: ignore[reportUnknownVariableType]

from src.config import (
    COLOR,
    FEATURES,
    METRICS_PATH,
    MODEL_DIR,
    MODEL_NAME,
    MODEL_PATH,
    MONTH,
    PRODUCTION_ALIAS,
    RANDOM_STATE,
    REPORTS_DIR,
    TAGS,
    TARGET,
    TEST_SIZE,
    YEAR,
)
from src.load_data import get_data
from src.preprocess import SplitData, preprocess_data, split_data
from src.tracking import setup_mlflow


def ensure_registered_model(client: MlflowClient) -> None:
    """Create the registered model on first use; reuse it afterwards."""
    try:
        client.create_registered_model(
            name=MODEL_NAME,
            tags={"framework": "scikit-learn"},
            description="Model to predict ride duration in NYC",
        )
    except MlflowException as exc:
        # Reuse the model only if it already exists; re-raise any other MLflow error.
        if exc.error_code != "RESOURCE_ALREADY_EXISTS":
            raise
        print(f"Registered model {MODEL_NAME} already exists. Reusing it.")


def get_production_rmse(client: MlflowClient) -> float | None:
    """Return the logged RMSE of the current production model, or None if there is none."""
    aliases = cast(dict[str, Any], client.get_registered_model(MODEL_NAME).aliases)  # type: ignore
    version = aliases.get(PRODUCTION_ALIAS)
    if version is None:
        return None

    run_id = client.get_model_version(MODEL_NAME, str(version)).run_id
    if run_id is None:
        return None

    return client.get_run(run_id).data.metrics.get("rmse")


def load_split(year: int = YEAR, month: int = MONTH) -> SplitData:
    """Download (if needed), clean and split one month of trips."""
    return split_data(preprocess_data(get_data(year=year, month=month)))


def fit_pipeline(X_train: pd.DataFrame, y_train: "pd.Series[float]") -> Pipeline:
    """Fit the DictVectorizer + LinearRegression pipeline."""
    pipeline = make_pipeline(DictVectorizer(), LinearRegression())
    pipeline.fit(X_train.to_dict(orient="records"), y_train)  # pyright: ignore[reportUnknownMemberType]
    return pipeline


def evaluate_rmse(model: Any, X: pd.DataFrame, y: "pd.Series[float]") -> float:
    """RMSE in minutes of `model` on (X, y)."""
    y_pred = model.predict(X.to_dict(orient="records"))
    return float(root_mean_squared_error(y, y_pred))


def train_model() -> dict[str, Any]:
    """Train, evaluate, log and register the model. Returns a summary of the run."""
    setup_mlflow()

    X_train, X_test, y_train, y_test = load_split()

    with mlflow.start_run() as run:
        run_id = run.info.run_id
        mlflow.set_tags(tags=TAGS)
        mlflow.log_params(
            {
                "year": YEAR,
                "month": MONTH,
                "color": COLOR,
                "features": FEATURES,
                "target": TARGET,
                "test_size": TEST_SIZE,
                "random_state": RANDOM_STATE,
                "n_train": len(X_train),
                "n_test": len(X_test),
            }
        )

        pipeline = fit_pipeline(X_train, y_train)
        rmse = evaluate_rmse(pipeline, X_test, y_test)
        mlflow.log_metric("rmse", rmse)

        model_info = mlflow_sklearn.log_model(  # pyright: ignore[reportUnknownMemberType]
            sk_model=pipeline, name="mlflow-model", serialization_format="skops"
        )

        client = MlflowClient()
        ensure_registered_model(client)

        # Read the current production RMSE before registering the new version.
        production_rmse = get_production_rmse(client)

        mv = client.create_model_version(
            name=MODEL_NAME,
            source=model_info.model_uri,
            model_id=model_info.model_id,
            run_id=run_id,
        )

        promoted = production_rmse is None or rmse < production_rmse
        if promoted:
            client.set_registered_model_alias(
                name=MODEL_NAME, version=mv.version, alias=PRODUCTION_ALIAS
            )
            print(
                f"Promoted {MODEL_NAME} v{mv.version} to '{PRODUCTION_ALIAS}' "
                f"(RMSE {rmse:.4f} vs previous {production_rmse})"
            )
        else:
            print(
                f"Registered {MODEL_NAME} v{mv.version} but kept the current "
                f"'{PRODUCTION_ALIAS}' model (RMSE {rmse:.4f} >= {production_rmse})"
            )
        mlflow.set_tag("promoted", promoted)

    # Always save this run's model: it is the DVC stage output, and DVC removes
    # outputs before running the stage. Production is tracked by the MLflow alias.
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)  # pyright: ignore[reportUnknownMemberType]
    print(f"Saved model to {MODEL_PATH}")

    summary: dict[str, Any] = {
        "run_id": run_id,
        "rmse": rmse,
        "model_name": MODEL_NAME,
        "model_version": mv.version,
        "promoted": promoted,
        "previous_production_rmse": production_rmse,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(summary, indent=2))
    print(f"Saved metrics to {METRICS_PATH}")

    return summary


if __name__ == "__main__":
    train_model()
