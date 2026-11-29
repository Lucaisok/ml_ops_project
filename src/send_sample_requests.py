"""Replay real taxi trips against the running API to populate metrics and the prediction log.

Examples:
    uv run python -m src.send_sample_requests                      # 500 trips from Feb 2024
    uv run python -m src.send_sample_requests --n 2000 --delay 0.05
    uv run python -m src.send_sample_requests --distance-factor 3  # deliberately shifted batch

Trips come from a month the model was not trained on (default: February 2024). They are
completed trips, so `trip_distance` is the measured taximeter distance, not a pickup-time estimate.
"""

import time

import click
import numpy as np
import requests

from src.config import COLOR, YEAR
from src.load_data import get_data
from src.preprocess import preprocess_data

MAX_TRIP_DISTANCE = 100.0  # upper bound enforced by the API schema


@click.command()
@click.option("--url", default="http://127.0.0.1:8000", show_default=True, help="API base URL.")
@click.option("--year", default=YEAR, show_default=True, type=int)
@click.option("--month", default=2, show_default=True, type=int, help="Month to replay.")
@click.option("--n", "n_requests", default=500, show_default=True, help="Number of trips to send.")
@click.option("--seed", default=42, show_default=True, help="Sampling seed.")
@click.option(
    "--distance-factor",
    default=1.0,
    show_default=True,
    help="Multiply trip_distance by this factor to simulate drift (capped at 100 miles).",
)
@click.option("--delay", default=0.0, show_default=True, help="Seconds to wait between requests.")
def main(
    url: str,
    year: int,
    month: int,
    n_requests: int,
    seed: int,
    distance_factor: float,
    delay: float,
) -> None:
    """Send a sample of real trips to POST /predict and summarise the results."""
    trips = preprocess_data(get_data(year=year, month=month, color=COLOR))
    sample = trips.sample(n=min(n_requests, len(trips)), random_state=seed)
    click.echo(f"Sending {len(sample)} trips from {COLOR} {year}-{month:02d} to {url}/predict")
    if distance_factor != 1.0:
        click.echo(f"Shifting trip_distance by x{distance_factor}")

    errors: list[float] = []
    failures = 0
    with requests.Session() as session:
        for i, row in enumerate(sample.itertuples(index=False), start=1):
            payload = {
                "PULocationID": int(row.PULocationID),
                "DOLocationID": int(row.DOLocationID),
                "trip_distance": min(float(row.trip_distance) * distance_factor, MAX_TRIP_DISTANCE),
            }
            try:
                response = session.post(f"{url}/predict", json=payload, timeout=5)
                response.raise_for_status()
            except requests.RequestException as exc:
                failures += 1
                click.echo(f"  request {i} failed: {exc}", err=True)
                if isinstance(exc, requests.ConnectionError):
                    raise click.ClickException(
                        f"API not reachable at {url}. Start it with `uv run uvicorn src.api:app`."
                    ) from exc
                continue

            errors.append(response.json()["duration_minutes"] - float(row.duration))
            if i % 100 == 0:
                click.echo(f"  {i}/{len(sample)} sent")
            if delay:
                time.sleep(delay)

    if errors:
        err = np.array(errors)
        click.echo(
            f"Done: {len(errors)} ok, {failures} failed | "
            f"MAE {np.abs(err).mean():.2f} min, RMSE {np.sqrt((err**2).mean()):.2f} min "
            "(vs. actual durations)"
        )
    else:
        click.echo(f"Done: 0 ok, {failures} failed")


if __name__ == "__main__":
    main()
