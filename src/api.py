"""Prediction API for the green-taxi ride-duration model.

Run with: uv run uvicorn src.api:app --reload
"""

import json
import logging
import threading
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from time import perf_counter
from typing import Any

import joblib  # pyright: ignore[reportMissingTypeStubs]
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field
from starlette.routing import Match

from src.config import METRICS_PATH, MODEL_NAME, MODEL_PATH, PREDICTION_LOG_PATH

logger = logging.getLogger(__name__)

# --- Prometheus metrics -------------------------------------------------------

HTTP_REQUESTS = Counter(
    "api_http_requests_total",
    "HTTP requests handled by the API.",
    ["method", "path", "status"],
)
HTTP_LATENCY = Histogram(
    "api_http_request_duration_seconds",
    "HTTP request latency in seconds.",
    ["method", "path"],
)
# Pre-create the error series at 0. Otherwise a series first appears already at its first value,
# and Prometheus' rate() misses that jump: the first errors would never show on the dashboard.
for _status in ("200", "422", "500"):
    HTTP_REQUESTS.labels("POST", "/predict", _status)

PREDICTIONS = Counter(
    "api_predictions_total",
    "Successful predictions served.",
)
PREDICTION_ERRORS = Counter(
    "api_prediction_errors_total",
    "Predictions that failed inside the model.",
)
PREDICTED_DURATION = Histogram(
    "api_predicted_duration_minutes",
    "Distribution of predicted ride durations in minutes.",
    buckets=(2, 5, 10, 15, 20, 30, 45, 60, 90, 120),
)
INPUT_TRIP_DISTANCE = Histogram(
    "api_input_trip_distance_miles",
    "Distribution of the trip_distance feature received by /predict.",
    buckets=(0.5, 1, 2, 3, 5, 7.5, 10, 15, 20, 50, 100),
)


# --- Schemas ------------------------------------------------------------------


class TripRequest(BaseModel):
    """A single taxi trip to predict the duration for."""

    PULocationID: int = Field(..., ge=1, le=265, description="Pickup taxi zone ID", examples=[74])
    DOLocationID: int = Field(..., ge=1, le=265, description="Drop-off taxi zone ID", examples=[75])
    trip_distance: float = Field(
        ..., gt=0, le=100, allow_inf_nan=False, description="Trip distance in miles", examples=[1.8]
    )


class PredictionResponse(BaseModel):
    """Predicted ride duration and the model that produced it."""

    duration_minutes: float = Field(..., description="Predicted ride duration in minutes")
    model_name: str
    model_run_id: str | None = Field(None, description="MLflow run that trained the model")


# --- Prediction log -----------------------------------------------------------

_LOG_LOCK = threading.Lock()


def _log_prediction(trip: TripRequest, duration: float, run_id: str | None) -> None:
    """Append one prediction as a JSON line; Evidently compares these with the training data."""
    record = {
        "timestamp": datetime.now(UTC).isoformat(),
        **trip.model_dump(),
        "prediction": duration,
        "model_run_id": run_id,
    }
    try:
        PREDICTION_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with _LOG_LOCK, PREDICTION_LOG_PATH.open("a") as f:
            f.write(json.dumps(record) + "\n")
    except OSError:
        # Monitoring must never break serving.
        logger.exception("Could not write prediction log to %s", PREDICTION_LOG_PATH)


# --- App ----------------------------------------------------------------------


def _load_run_id() -> str | None:
    """Read the MLflow run ID that `src.train` wrote next to the model, if present."""
    if not METRICS_PATH.exists():
        return None
    return json.loads(METRICS_PATH.read_text()).get("run_id")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    """Load the trained model once at startup."""
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model not found at {MODEL_PATH}. Run `uv run dvc repro` (or `uv run dvc pull`) first."
        )
    app.state.model = joblib.load(MODEL_PATH)  # pyright: ignore[reportUnknownMemberType]
    app.state.run_id = _load_run_id()
    yield


app = FastAPI(title="Green Taxi Ride Duration API", version="1.0.0", lifespan=lifespan)


def _route_template(request: Request) -> str:
    """Return the matched route path (e.g. `/predict`) to keep label cardinality bounded."""
    for route in request.app.routes:
        match, _ = route.matches(request.scope)
        if match == Match.FULL:
            return getattr(route, "path", "unmatched")
    return "unmatched"


@app.middleware("http")
async def record_http_metrics(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Count every request and time it, labelled by method, route and status code."""
    path = _route_template(request)
    start = perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        HTTP_LATENCY.labels(request.method, path).observe(perf_counter() - start)
        HTTP_REQUESTS.labels(request.method, path, str(status)).inc()


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check."""
    return {"status": "ok"}


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    """Expose Prometheus metrics in the text exposition format."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictionResponse)
def predict(trip: TripRequest, request: Request) -> PredictionResponse:
    """Predict the ride duration in minutes for one trip."""
    # Match the training preprocessing: location IDs are categorical strings.
    features: dict[str, Any] = {
        "PULocationID": str(trip.PULocationID),
        "DOLocationID": str(trip.DOLocationID),
        "trip_distance": trip.trip_distance,
    }
    try:
        prediction = float(request.app.state.model.predict([features])[0])
    except Exception as exc:
        PREDICTION_ERRORS.inc()
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction unavailable") from exc

    duration = round(prediction, 2)
    run_id: str | None = request.app.state.run_id

    PREDICTIONS.inc()
    PREDICTED_DURATION.observe(duration)
    INPUT_TRIP_DISTANCE.observe(trip.trip_distance)
    _log_prediction(trip, duration, run_id)

    return PredictionResponse(duration_minutes=duration, model_name=MODEL_NAME, model_run_id=run_id)
