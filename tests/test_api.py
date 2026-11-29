"""Smoke tests for the prediction API, run against the real trained model.

Run with: uv run pytest
Needs models/model.joblib, so train first (`uv run dvc repro`). CI runs these after training.
"""

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import src.api as api
from src.config import METRICS_PATH, MODEL_PATH

pytestmark = pytest.mark.skipif(
    not MODEL_PATH.exists(), reason="No trained model; run `uv run dvc repro` first."
)

VALID_TRIP = {"PULocationID": 74, "DOLocationID": 75, "trip_distance": 1.8}


@pytest.fixture
def log_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Send the prediction log to a temp file so tests never touch logs/predictions.jsonl."""
    path = tmp_path / "predictions.jsonl"
    monkeypatch.setattr(api, "PREDICTION_LOG_PATH", path)
    return path


@pytest.fixture
def client(log_path: Path) -> Iterator[TestClient]:
    with TestClient(api.app) as test_client:  # runs the lifespan, i.e. loads the model
        yield test_client


def metric_value(text: str, line_prefix: str) -> float:
    """Return the value of the first Prometheus sample line starting with `line_prefix`."""
    for line in text.splitlines():
        if line.startswith(line_prefix):
            return float(line.rsplit(" ", 1)[1])
    raise AssertionError(f"{line_prefix!r} not found in /metrics")


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_returns_plausible_duration(client: TestClient) -> None:
    response = client.post("/predict", json=VALID_TRIP)
    assert response.status_code == 200
    body = response.json()
    # A 1.8-mile trip should take a few minutes to half an hour, not zero or hours.
    assert 1 < body["duration_minutes"] < 30
    assert body["model_name"] == "green-taxi-ride-duration"
    if METRICS_PATH.exists():
        assert body["model_run_id"] == json.loads(METRICS_PATH.read_text())["run_id"]


def test_longer_trip_takes_longer(client: TestClient) -> None:
    short = client.post("/predict", json={**VALID_TRIP, "trip_distance": 1.0}).json()
    long = client.post("/predict", json={**VALID_TRIP, "trip_distance": 10.0}).json()
    assert long["duration_minutes"] > short["duration_minutes"]


@pytest.mark.parametrize(
    "bad_field",
    [
        {"PULocationID": 0},
        {"DOLocationID": 266},
        {"trip_distance": -1},
        {"trip_distance": 0},
        {"trip_distance": 101},
    ],
)
def test_invalid_input_is_rejected(client: TestClient, bad_field: dict[str, float]) -> None:
    assert client.post("/predict", json={**VALID_TRIP, **bad_field}).status_code == 422


def test_missing_field_is_rejected(client: TestClient) -> None:
    trip = {k: v for k, v in VALID_TRIP.items() if k != "trip_distance"}
    assert client.post("/predict", json=trip).status_code == 422


def test_prediction_is_logged(client: TestClient, log_path: Path) -> None:
    body = client.post("/predict", json=VALID_TRIP).json()
    records = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert len(records) == 1
    assert records[0]["prediction"] == body["duration_minutes"]
    assert records[0]["trip_distance"] == VALID_TRIP["trip_distance"]


def test_metrics_count_predictions(client: TestClient) -> None:
    before = metric_value(client.get("/metrics").text, "api_predictions_total ")
    client.post("/predict", json=VALID_TRIP)
    client.post("/predict", json={**VALID_TRIP, "trip_distance": -1})
    text = client.get("/metrics").text
    assert metric_value(text, "api_predictions_total ") == before + 1
    assert metric_value(
        text, 'api_http_requests_total{method="POST",path="/predict",status="422"}'
    ) >= 1
