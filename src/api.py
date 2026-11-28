"""Prediction API for the green-taxi ride-duration model.

Run with: uv run uvicorn src.api:app --reload
"""

import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

import joblib  # pyright: ignore[reportMissingTypeStubs]
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from src.config import METRICS_PATH, MODEL_NAME, MODEL_PATH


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


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(trip: TripRequest, request: Request) -> PredictionResponse:
    """Predict the ride duration in minutes for one trip."""
    # Match the training preprocessing: location IDs are categorical strings.
    features: dict[str, Any] = {
        "PULocationID": str(trip.PULocationID),
        "DOLocationID": str(trip.DOLocationID),
        "trip_distance": trip.trip_distance,
    }
    prediction = float(request.app.state.model.predict([features])[0])
    return PredictionResponse(
        duration_minutes=round(prediction, 2),
        model_name=MODEL_NAME,
        model_run_id=request.app.state.run_id,
    )
