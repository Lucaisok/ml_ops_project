"""Retrain the model when the drift check detects dataset drift.

1. Drift check: compare current traffic with the training reference (src.generate_report).
   Current traffic is either the API prediction log (default) or a sample of a month's
   real trips (`--current-month`, used in CI where there is no API log).
2. If dataset drift is found (or `--force`): train a challenger on newer labelled data.
3. Evaluate challenger and current production model on the SAME new test split.
4. Promote the challenger (MLflow `production` alias + models/model.joblib) only if it wins.

Examples:
    uv run python -m src.retrain_on_drift                      # check the API prediction log
    uv run python -m src.retrain_on_drift --current-month 2    # check February trips
    uv run python -m src.retrain_on_drift --current-month 2 --distance-factor 3   # simulate drift

Every outcome is written to reports/retrain_decision.json (and to the GitHub job summary in CI).
"""

import json
import os
from datetime import UTC, datetime
from typing import Any

import click
import joblib  # pyright: ignore[reportMissingTypeStubs]
import mlflow
import mlflow.sklearn as mlflow_sklearn
import pandas as pd
from mlflow import MlflowClient

from src.config import (
    COLOR,
    METRICS_PATH,
    MODEL_DIR,
    MODEL_NAME,
    MODEL_PATH,
    MONTH,
    PRODUCTION_ALIAS,
    REPORTS_DIR,
    TAGS,
    YEAR,
)
from src.generate_report import (
    CATEGORICAL,
    NUMERICAL,
    DriftResult,
    echo_result,
    load_current,
    run_drift_check,
)
from src.load_data import get_data
from src.preprocess import preprocess_data
from src.tracking import setup_mlflow
from src.train import ensure_registered_model, evaluate_rmse, fit_pipeline, load_split

DRIFT_REPORT_PATH = REPORTS_DIR / "retrain_drift_report.html"
DECISION_PATH = REPORTS_DIR / "retrain_decision.json"
MAX_TRIP_DISTANCE = 100.0
PREDICTION_LOG_HINT = "logs/predictions.jsonl"


def load_production_model() -> Any | None:
    """The model behind the registry's `production` alias, or None if there is none yet."""
    try:
        return mlflow_sklearn.load_model(f"models:/{MODEL_NAME}@{PRODUCTION_ALIAS}")
    except Exception:  # noqa: BLE001 - no registered model/alias yet
        return None


def month_as_current(
    year: int, month: int, n: int, distance_factor: float, seed: int = 42
) -> pd.DataFrame:
    """A sample of a month's real trips, scored by the served model, shaped like the API log."""
    trips = preprocess_data(get_data(year=year, month=month, color=COLOR))
    current = trips.sample(n=min(n, len(trips)), random_state=seed).copy()
    current["trip_distance"] = (current["trip_distance"] * distance_factor).clip(
        upper=MAX_TRIP_DISTANCE
    )
    served_model = joblib.load(MODEL_PATH)  # pyright: ignore[reportUnknownMemberType]
    current["prediction"] = served_model.predict(
        current[CATEGORICAL + ["trip_distance"]].to_dict(orient="records")
    )
    return current[CATEGORICAL + NUMERICAL]


def write_decision(decision: dict[str, Any]) -> None:
    """Persist the decision as JSON and, inside GitHub Actions, as a job summary."""
    DECISION_PATH.parent.mkdir(parents=True, exist_ok=True)
    DECISION_PATH.write_text(json.dumps(decision, indent=2))
    click.echo(f"Decision written to {DECISION_PATH}")

    summary_path = os.getenv("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return
    lines = [
        "## Retrain on drift",
        "",
        f"- **Current data:** {decision['current_source']} ({decision['n_current']} rows)",
        f"- **Drifted columns:** {decision['drift_share']:.0%} "
        f"({', '.join(decision['drifted_columns']) or 'none'})",
        f"- **Dataset drift:** {'yes' if decision['dataset_drift'] else 'no'}",
        f"- **Action:** {decision['action']}",
    ]
    if "challenger_rmse" in decision:
        lines += [
            "",
            f"| Model | RMSE on {decision['evaluated_on']} test split |",
            "|---|---|",
            f"| Challenger (trained on {decision['trained_on']}) | {decision['challenger_rmse']:.3f} |",
            f"| Production | {decision['production_rmse'] if decision['production_rmse'] is None else round(decision['production_rmse'], 3)} |",
        ]
    with open(summary_path, "a") as f:
        f.write("\n".join(lines) + "\n")


def retrain(year: int, month: int, drift: DriftResult, trigger: str) -> dict[str, Any]:
    """Train a challenger on (year, month), compare it with production, promote if better."""
    client = MlflowClient()
    ensure_registered_model(client)
    production = load_production_model()

    X_train, X_test, y_train, y_test = load_split(year=year, month=month)
    challenger = fit_pipeline(X_train, y_train)
    challenger_rmse = evaluate_rmse(challenger, X_test, y_test)
    production_rmse = evaluate_rmse(production, X_test, y_test) if production else None
    promoted = production_rmse is None or challenger_rmse < production_rmse

    with mlflow.start_run(run_name=f"retrain-{year}-{month:02d}") as run:
        mlflow.set_tags(
            {**TAGS, "year": year, "month": month, "trigger": trigger, "promoted": promoted}
        )
        mlflow.log_params(
            {
                "year": year,
                "month": month,
                "n_train": len(X_train),
                "n_test": len(X_test),
                "drift_share": drift.share,
                "drifted_columns": drift.drifted,
            }
        )
        mlflow.log_metric("rmse", challenger_rmse)
        if production_rmse is not None:
            # Same test split for both models, so this comparison is fair.
            mlflow.log_metric("production_rmse_same_test", production_rmse)
        mlflow.log_artifact(str(drift.report_path), artifact_path="drift")
        model_info = mlflow_sklearn.log_model(  # pyright: ignore[reportUnknownMemberType]
            sk_model=challenger, name="mlflow-model", serialization_format="skops"
        )
        version = client.create_model_version(
            name=MODEL_NAME,
            source=model_info.model_uri,
            model_id=model_info.model_id,
            run_id=run.info.run_id,
        ).version
        if promoted:
            client.set_registered_model_alias(MODEL_NAME, PRODUCTION_ALIAS, version)

    if promoted:
        # The API serves models/model.joblib; restart it to pick up the new model.
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(challenger, MODEL_PATH)  # pyright: ignore[reportUnknownMemberType]
        METRICS_PATH.write_text(
            json.dumps(
                {
                    "run_id": run.info.run_id,
                    "rmse": challenger_rmse,
                    "model_name": MODEL_NAME,
                    "model_version": int(version),
                    "promoted": True,
                    "previous_production_rmse": production_rmse,
                    "trained_on": f"{year}-{month:02d}",
                    "trigger": trigger,
                },
                indent=2,
            )
        )

    return {
        "action": f"promoted v{version}" if promoted else f"registered v{version}, kept production",
        "trained_on": f"{year}-{month:02d}",
        "evaluated_on": f"{year}-{month:02d}",
        "challenger_rmse": challenger_rmse,
        "production_rmse": production_rmse,
        "promoted": promoted,
        "model_version": int(version),
        "run_id": run.info.run_id,
    }


@click.command()
@click.option("--last", type=int, default=None, help="Log mode: only the most recent N requests.")
@click.option(
    "--current-month", type=int, default=None, help="Use this month's trips instead of the log."
)
@click.option("--sample", default=1000, show_default=True, help="Month mode: rows to sample.")
@click.option(
    "--distance-factor",
    default=1.0,
    show_default=True,
    help="Month mode: multiply trip_distance to SIMULATE drift in the check (not in training).",
)
@click.option("--year", default=YEAR, show_default=True)
@click.option(
    "--train-month",
    type=int,
    default=None,
    help="Month to retrain on. Default: --current-month, else the month after the training month.",
)
@click.option("--force", is_flag=True, help="Retrain even without dataset drift.")
def main(
    last: int | None,
    current_month: int | None,
    sample: int,
    distance_factor: float,
    year: int,
    train_month: int | None,
    force: bool,
) -> None:
    """Check for drift; retrain, evaluate and maybe promote a new model if drift is found."""
    setup_mlflow()

    if current_month is not None:
        current = month_as_current(year, current_month, sample, distance_factor)
        source = f"{COLOR} {year}-{current_month:02d} trips"
        if distance_factor != 1.0:
            source += f", trip_distance x{distance_factor} (simulated)"
    else:
        current = load_current(last)
        source = f"API prediction log ({PREDICTION_LOG_HINT})"

    drift = run_drift_check(current, DRIFT_REPORT_PATH)
    echo_result(drift)

    decision: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "current_source": source,
        "n_current": drift.n_current,
        "drift_share": drift.share,
        "drifted_columns": drift.drifted,
        "dataset_drift": drift.dataset_drift,
    }

    if not drift.dataset_drift and not force:
        decision["action"] = "no dataset drift, no retraining"
        click.echo("No dataset drift -> keeping the current model.")
        write_decision(decision)
        return

    target_month = train_month or current_month or MONTH + 1
    trigger = "drift" if drift.dataset_drift else "forced"
    click.echo(f"Retraining on {COLOR} {year}-{target_month:02d} (trigger: {trigger}) ...")
    decision |= {"trigger": trigger, **retrain(year, target_month, drift, trigger)}

    prod = decision["production_rmse"]
    click.echo(
        f"Challenger RMSE {decision['challenger_rmse']:.3f} vs production "
        f"{'n/a' if prod is None else f'{prod:.3f}'} on {decision['evaluated_on']} test split "
        f"-> {decision['action']}"
    )
    if decision["promoted"]:
        click.echo("Restart the API to serve it: docker compose restart api")
    write_decision(decision)


if __name__ == "__main__":
    main()
