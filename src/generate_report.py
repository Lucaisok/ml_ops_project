"""Build an Evidently drift report: training data (reference) vs. logged API predictions (current).

Examples:
    uv run python -m src.generate_report                  # whole prediction log
    uv run python -m src.generate_report --last 100       # only the most recent 100 requests
    uv run python -m src.generate_report --fail-on-drift  # exit code 1 if dataset drift is detected

Reference = the held-out January test split, scored by the same model artifact the API serves,
so both the input features and the prediction column can be compared.
"""

import json
from pathlib import Path
from typing import Any

import click
import joblib  # pyright: ignore[reportMissingTypeStubs]
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset, DataSummaryPreset

from src.config import MODEL_PATH, PREDICTION_LOG_PATH, REPORTS_DIR
from src.load_data import get_data
from src.preprocess import preprocess_data, split_data

DEFAULT_REPORT_PATH = REPORTS_DIR / "drift_report.html"
MIN_CURRENT_ROWS = 30  # demo guard, not a statistical guarantee
DRIFT_SHARE = 0.5  # dataset drift = at least this share of columns drifted
# ~260 taxi zones are too sparse for Evidently's default Jensen-Shannon test on small batches:
# a random 300-row sample of the training data itself was flagged as drifted. Chi-square
# accounts for sample size, so it only flags real shifts.
CAT_METHOD = "chisquare"

CATEGORICAL = ["PULocationID", "DOLocationID"]
NUMERICAL = ["trip_distance", "prediction"]
DATA_DEFINITION = DataDefinition(numerical_columns=NUMERICAL, categorical_columns=CATEGORICAL)


def load_reference() -> pd.DataFrame:
    """January test split plus the served model's predictions on it."""
    _, X_test, _, _ = split_data(preprocess_data(get_data()))
    model = joblib.load(MODEL_PATH)  # pyright: ignore[reportUnknownMemberType]
    reference = X_test.copy()
    reference["prediction"] = model.predict(reference.to_dict(orient="records"))
    return reference


def load_current(last: int | None) -> pd.DataFrame:
    """Rows from the API prediction log, with location IDs as strings like in training."""
    if not PREDICTION_LOG_PATH.exists():
        raise click.ClickException(
            f"No prediction log at {PREDICTION_LOG_PATH}. "
            "Start the API and run `uv run python -m src.send_sample_requests` first."
        )
    current = pd.read_json(PREDICTION_LOG_PATH, lines=True)
    if last:
        current = current.tail(last)
    if len(current) < MIN_CURRENT_ROWS:
        raise click.ClickException(
            f"Only {len(current)} logged predictions; send at least {MIN_CURRENT_ROWS} first."
        )
    current[CATEGORICAL] = current[CATEGORICAL].astype(str)
    return current[CATEGORICAL + NUMERICAL]


def summarise(snapshot_dict: dict[str, Any]) -> tuple[float, list[str]]:
    """Return (share of drifted columns, names of drifted columns) from a snapshot."""
    share = 0.0
    drifted: list[str] = []
    for metric in snapshot_dict["metrics"]:
        config = metric["config"]
        if config["type"].endswith("DriftedColumnsCount"):
            share = float(metric["value"]["share"])
        elif config["type"].endswith("ValueDrift"):
            value, threshold = float(metric["value"]), float(config["threshold"])
            # Distance metrics flag drift above the threshold; p-value tests (K-S, chi-square) below.
            is_distance = "distance" in config["method"].lower()
            is_drift = value >= threshold if is_distance else value < threshold
            if is_drift:
                drifted.append(f"{config['column']} ({config['method']}={value:.3g})")
    return share, drifted


@click.command()
@click.option("--last", type=int, default=None, help="Only use the most recent N logged requests.")
@click.option(
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    default=DEFAULT_REPORT_PATH,
    show_default=True,
)
@click.option("--fail-on-drift", is_flag=True, help="Exit with code 1 when dataset drift is found.")
def main(last: int | None, output: Path, fail_on_drift: bool) -> None:
    """Compare logged predictions with the training reference and write an HTML report."""
    current = load_current(last)
    reference = load_reference()
    click.echo(f"Reference: {len(reference)} training rows | Current: {len(current)} API requests")

    report = Report(
        [DataDriftPreset(drift_share=DRIFT_SHARE, cat_method=CAT_METHOD), DataSummaryPreset()]
    )
    snapshot = report.run(
        current_data=Dataset.from_pandas(current, data_definition=DATA_DEFINITION),
        reference_data=Dataset.from_pandas(reference, data_definition=DATA_DEFINITION),
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(output))
    share, drifted = summarise(json.loads(snapshot.json()))
    dataset_drift = share >= DRIFT_SHARE

    click.echo(f"Drifted columns: {share:.0%} -> {', '.join(drifted) if drifted else 'none'}")
    click.echo(f"Dataset drift: {'YES' if dataset_drift else 'no'} (threshold {DRIFT_SHARE:.0%})")
    click.echo(f"Report written to {output}")

    if fail_on_drift and dataset_drift:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
