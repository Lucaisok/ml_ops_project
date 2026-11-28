import mlflow
import mlflow.sklearn as mlflow_sklearn
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.pipeline import make_pipeline  # pyright: ignore[reportUnknownVariableType]

from src.config import TAGS
from src.load_data import get_data
from src.preprocess import preprocess_data, split_data


def train_model():
    data = get_data()
    processed_data = preprocess_data(data)
    (X_train, X_test, y_train, y_test) = split_data(processed_data)

    with mlflow.start_run():
        mlflow.set_tags(tags=TAGS)

        pipeline = make_pipeline(DictVectorizer(), LinearRegression())
        pipeline.fit(X_train.to_dict(orient="records"), y_train)  # pyright: ignore[reportUnknownMemberType]

        y_pred = pipeline.predict(X_test.to_dict(orient="records"))  # pyright: ignore[reportUnknownMemberType]
        rmse = root_mean_squared_error(y_test, y_pred)
        mlflow.log_metric("rmse", rmse)
        model_info = mlflow_sklearn.log_model(  # pyright: ignore[reportUnknownMemberType]
            sk_model=pipeline, name="mlflow-model", serialization_format="skops"
        )
        active_run = mlflow.active_run()
        assert active_run is not None
        run_id = active_run.info.run_id

        client = MlflowClient()
        model_name = "green-taxi-ride-duration"

        try:
            client.create_registered_model(
                name=model_name,
                tags={"framework": "scikit-learn"},
                description="Model to predict ride duration in NYC",
            )
        except MlflowException as exc:
            # Reuse the model only if it already exists; re-raise any other MLflow error.
            if exc.error_code != "RESOURCE_ALREADY_EXISTS":
                raise
            print(f"Registered model {model_name} already exists. Reusing it.")

        mv = client.create_model_version(
            name=model_name,
            source=model_info.model_uri,
            model_id=model_info.model_id,
            run_id=run_id,
        )

        client.set_registered_model_alias(
            name=model_name,
            version=mv.version,
            alias="production",
        )
