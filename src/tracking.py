import mlflow

from src.config import DEVELOPER, MLFLOW_EXPERIMENT_NAME, MLFLOW_TRACKING_URI


def setup_mlflow(
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
    tracking_uri: str = MLFLOW_TRACKING_URI,
) -> str:
    """Point MLflow at the tracking store and activate the experiment.

    Creates the experiment on first use. Returns the experiment ID.
    """
    mlflow.set_tracking_uri(tracking_uri)

    exp = mlflow.get_experiment_by_name(experiment_name)
    if exp is None:
        experiment_id = mlflow.create_experiment(  # pyright: ignore[reportUnknownMemberType]
            name=experiment_name,
            tags={"developer": DEVELOPER},
        )
        print(f"Created experiment: {experiment_name} (ID: {experiment_id})")
    else:
        experiment_id = exp.experiment_id
        print(f"Using existing experiment: {experiment_name} (ID: {experiment_id})")

    mlflow.set_experiment(experiment_name)  # pyright: ignore[reportUnknownMemberType]
    return experiment_id
