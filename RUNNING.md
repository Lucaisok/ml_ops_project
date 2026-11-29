# How to Run the Project

This guide takes you from a fresh clone to a trained model, a running prediction API, live metrics and a drift report. Run every command from the project root.

> **Scope:** the model replays *completed* green-taxi trips. `trip_distance` is the distance the taximeter measured during the trip, not an estimate known at pickup, so the API is a historical-replay demo, not a pickup-time predictor.

## Overview

| Step | Command | Output |
|---|---|---|
| 1. Install | `uv sync` | `.venv/` |
| 2. Train | `uv run dvc repro` | `models/model.joblib`, `reports/train_metrics.json`, MLflow run |
| 3. Serve | `uv run uvicorn src.api:app` | API on <http://127.0.0.1:8000> |
| 4. Send traffic | `uv run python -m src.send_sample_requests` | `logs/predictions.jsonl`, Prometheus metrics |
| 5. Drift report | `uv run python -m src.generate_report` | `reports/drift_report.html` |
| 6. Monitoring stack | `docker compose up -d --build` | API + Prometheus + Grafana in Docker |
| 7. Retrain on drift | `uv run python -m src.retrain_on_drift` | `reports/retrain_decision.json`, maybe a new production model |

## 1. Install

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13 (see [.python-version](.python-version)).

```bash
uv sync
cp .env.example .env   # local MLflow tracking URI; never commit .env
```

## 2. Train the model

The DVC pipeline in [dvc.yaml](dvc.yaml) runs [src/train.py](src/train.py) on the January 2024 green-taxi data.

```bash
uv run dvc pull    # fetch the versioned training data from the DVC remote
uv run dvc repro   # train (skipped if data and code are unchanged)
```

The DVC remote is a local folder (`../../ml_ops_dvc_local`). On a machine without it, skip `dvc pull`; the training data is downloaded automatically from the NYC TLC site.

Each run:

- Logs parameters, the RMSE and the model to MLflow (experiment `green-taxi-monitoring`).
- Registers a new version of `green-taxi-ride-duration` and moves the `production` alias to it if its RMSE beats the current production model.
- Saves the model to `models/model.joblib` and the metrics and run ID to `reports/train_metrics.json`.

To browse runs:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://127.0.0.1:5000
```

### In CI

[.github/workflows/cml.yaml](.github/workflows/cml.yaml) runs on every pull request to `main`:

1. Trains the model with `dvc repro`, logging to a fresh MLflow SQLite store.
2. Runs the API smoke tests against the model it just trained (see [Tests](#tests)).
3. Uploads `mlflow.db`, `mlruns/`, the model and the metrics as the workflow artifact `mlflow-run-<number>`, kept for 30 days.
4. Posts the training metrics and a link to the run as a PR comment.

To inspect a CI training run, download the artifact from the run's **Summary** page, unzip it into an empty folder, and run `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db` there.

## 3. Start the API

```bash
uv run uvicorn src.api:app --reload
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness check |
| `POST /predict` | Predict a ride duration |
| `GET /metrics` | Prometheus metrics |
| `GET /docs` | Swagger UI |

Example request:

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"PULocationID": 74, "DOLocationID": 75, "trip_distance": 1.8}'
```

```json
{"duration_minutes": 10.55, "model_name": "green-taxi-ride-duration", "model_run_id": "d001ee50..."}
```

Inputs are validated: zone IDs must be 1–265 and `trip_distance` must be between 0 and 100 miles. Invalid requests return `422`.

Every successful prediction is appended to `logs/predictions.jsonl`. Set `PREDICTION_LOG_PATH` to write it somewhere else.

## 4. Send sample traffic

With the API running, open a second terminal and replay real trips from February 2024, a month the model never saw:

```bash
uv run python -m src.send_sample_requests                   # 500 trips
uv run python -m src.send_sample_requests --n 2000 --delay 0.05
```

The script prints MAE and RMSE against the actual trip durations when it finishes.

To simulate drift, send a deliberately shifted batch:

```bash
uv run python -m src.send_sample_requests --n 300 --distance-factor 3
```

Options: `--url`, `--year`, `--month`, `--n`, `--seed`, `--distance-factor`, `--delay`. Run with `--help` for details.

### Metrics exposed at `/metrics`

| Metric | Type | Meaning |
|---|---|---|
| `api_http_requests_total{method,path,status}` | counter | All requests, including 4xx/5xx |
| `api_http_request_duration_seconds{method,path}` | histogram | Request latency |
| `api_predictions_total` | counter | Successful predictions |
| `api_prediction_errors_total` | counter | Model failures |
| `api_predicted_duration_minutes` | histogram | Distribution of predictions (output drift) |
| `api_input_trip_distance_miles` | histogram | Distribution of `trip_distance` (input drift) |

## 5. Generate the Evidently drift report

```bash
uv run python -m src.generate_report             # whole prediction log
uv run python -m src.generate_report --last 300  # only the most recent 300 requests
```

The report compares two datasets:

- **Reference:** the held-out January test split, scored by the same `models/model.joblib` the API serves.
- **Current:** the rows in `logs/predictions.jsonl`.

It checks `PULocationID`, `DOLocationID`, `trip_distance` and `prediction` for drift, and adds a data summary. Open `reports/drift_report.html` in a browser. The terminal also prints which columns drifted and whether the whole dataset counts as drifted (at least 3 of the 4 columns).

Drift tests: `trip_distance` and `prediction` use Evidently's default test (Wasserstein distance for large reference sets). The zone IDs use **chi-square** instead of the default Jensen-Shannon distance, because with about 260 zones and a few hundred requests, Jensen-Shannon flagged even a random sample of the training data as drifted. `DOLocationID` is usually flagged even for normal February traffic, because chi-square picks up small changes in the zone mix. Sometimes both zone columns are flagged. That's why the dataset verdict needs **3 of the 4 columns** to drift: in testing, every normal February batch (100 to 1,500 requests) stayed at or below 2 of 4, and every ×3 distance shift reached 3 or 4 of 4. The trade-off is that a shift in distance and predictions alone, with an unchanged zone mix, would not count as dataset drift; the per-column results in the report still show it. Batches of 300 or more give the most stable results.

`--fail-on-drift` makes the script exit with code `1` when it finds dataset drift, so it can trigger retraining in a script or CI job.

### Suggested drift demo

```bash
rm -f logs/predictions.jsonl
uv run python -m src.send_sample_requests --n 500
uv run python -m src.generate_report --output reports/drift_normal.html
uv run python -m src.send_sample_requests --n 300 --distance-factor 3
uv run python -m src.generate_report --last 300 --output reports/drift_shifted.html
```

Expect little or no drift for the normal February batch. The shifted batch should show `trip_distance` and `prediction` drifting, and a much higher MAE in the request script's summary.

## 6. Run the full monitoring stack (Docker)

Requires Docker Desktop to be running. Train first so `models/model.joblib` exists, and stop any local `uvicorn` on port 8000.

```bash
docker compose up -d --build
uv run python -m src.send_sample_requests --n 2000 --delay 0.05   # traffic for the graphs
```

| Service | URL | Notes |
|---|---|---|
| API | <http://127.0.0.1:8000/docs> | Same API as step 3, running in a container |
| Prometheus | <http://127.0.0.1:9090/targets> | `taxi-api` target should be **UP**; it scrapes `/metrics` every 5 s |
| Grafana | <http://127.0.0.1:3000> | Opens on the *Green Taxi Ride Duration API* dashboard; no login needed to view (`admin` / `admin` to edit) |

The dashboard ([monitoring/grafana/dashboards/taxi-api.json](monitoring/grafana/dashboards/taxi-api.json)) has two rows:

- **Service health:** predictions served, requests per second, error rate (4xx + 5xx), model errors, request rate by endpoint and status, and `/predict` latency (p50/p95/p99).
- **Model behaviour:** mean, median and p90 of the predicted duration and of the `trip_distance` input. Send a `--distance-factor 3` batch and watch both lines jump; then confirm with the Evidently report.

How the pieces connect:

- The container mounts `models/` and `reports/` read-only. After retraining, run `docker compose restart api` to serve the new model.
- `logs/` is shared with the host, so `uv run python -m src.generate_report` on the host reads the predictions the container logged.
- Prometheus and Grafana are configured from files in [monitoring/](monitoring/) (scrape config, data source, dashboard), so nothing has to be clicked together by hand.

Stop the stack with `docker compose down`. Prometheus data is not persisted, so the graphs start empty on the next `up`.

## 7. Retrain on drift

```bash
uv run python -m src.retrain_on_drift                        # check the API prediction log
uv run python -m src.retrain_on_drift --current-month 2      # check February trips instead
uv run python -m src.retrain_on_drift --current-month 2 --distance-factor 3   # simulate drift
```

What happens:

1. **Drift check.** It compares the current data with the January reference and writes `reports/retrain_drift_report.html`.
2. **No dataset drift (3 of 4 columns)?** It stops and keeps the current model. `--force` retrains anyway.
3. **Drift?** It trains a challenger on the newer month: `--train-month`, which defaults to `--current-month`, otherwise February.
4. **Fair comparison.** It evaluates the challenger and the registry's `production` model on the same test split of that month.
5. **Promote or keep.** The challenger is always registered in MLflow (tag `trigger=drift`). If it wins, it gets the `production` alias and replaces `models/model.joblib` and `reports/train_metrics.json`. Run `docker compose restart api` to serve it.

The decision is saved in `reports/retrain_decision.json`.

**This changes your local state when a model is promoted.** It moves the `production` alias in your MLflow registry and overwrites `models/model.joblib`, after which `dvc status` reports the model as changed. Run `uv run dvc repro` to return to the pipeline's model.

### In CI

[.github/workflows/retrain-on-drift.yaml](.github/workflows/retrain-on-drift.yaml) runs on the 1st of each month and from **Actions → Retrain on drift → Run workflow**:

- **Inputs:** `current_month` (default `2`) and `distance_factor` (default `1.0`; use `3` to see the retraining path).
- **What it does:** it trains the January baseline as production in a fresh MLflow store, then runs the drift check and possible retraining.
- **Results:** the job summary shows the decision. The artifact `retrain-on-drift-<n>` holds the drift report, the decision JSON, the model and the MLflow store.

## Tests

```bash
uv run pytest -v
```

[tests/test_api.py](tests/test_api.py) has 11 smoke tests that start the API in-process with the real `models/model.joblib`:

- `/health` responds.
- `/predict` returns a plausible duration for a 1.8-mile trip and reports the right model run ID.
- A longer trip is predicted to take longer.
- Invalid or missing inputs return `422`.
- Each prediction is written to the log (a temp file during tests, so `logs/predictions.jsonl` is never touched).
- `/metrics` counts predictions and errors.

The tests are skipped if no model has been trained yet.

## Monitoring at a glance

| Tool | Answers | Data | When |
|---|---|---|---|
| Prometheus | Is the service healthy? | Numbers scraped from `/metrics` | Live, every few seconds |
| Grafana | Dashboards over Prometheus data | Queries Prometheus | Live |
| Evidently | Has the data changed compared with training? | Full rows from the prediction log | When you run the report |

## Generated files

| Path | Created by | In git? |
|---|---|---|
| `data/*.parquet` | `get_data` / DVC | No (tracked by DVC) |
| `models/model.joblib` | `dvc repro` | No (DVC output) |
| `reports/train_metrics.json` | `dvc repro` | Yes |
| `mlflow.db`, `mlruns/` | training | No |
| `logs/predictions.jsonl` | API | No |
| `reports/*.html` | `generate_report`, `retrain_on_drift` | No |
| `reports/retrain_decision.json` | `retrain_on_drift` | No |
| `mlflow-run-<n>` artifact | CI | GitHub Actions, 30 days |
