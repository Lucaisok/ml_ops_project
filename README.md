# Green Taxi Ride Duration: an End-to-End MLOps Workflow

This project takes a notebook model that predicts NYC green-taxi ride durations and turns it into a reproducible, automated and monitored system:

**versioned data → tracked training → CI retraining → prediction API → live metrics and drift reports.**

The model itself is deliberately simple: a linear regression on three features. The work is in the operations around it.

> **Scope:** the model replays *completed* trips. `trip_distance` is the taximeter distance measured during the ride, not an estimate known at pickup, so the API is a historical-replay demo of the MLOps workflow, not a pickup-time predictor.

## Results at a glance

| | Value |
|---|---|
| Training data | Green taxi, January 2024: 41,908 train / 10,478 test trips (rides of 1–60 min) |
| Test RMSE (January) | **5.07 min** |
| Replay on unseen February trips (1,500 requests) | MAE 3.45 min, no dataset drift |
| Replay with `trip_distance` ×3 (600 requests) | MAE 13.31 min, **dataset drift detected** (4/4 columns) |
| Retraining on drift | Challenger trained on February beats production on February's test split (RMSE 5.31 vs 5.35) and is promoted |
| CI | Trains, runs 11 API smoke tests and stores the MLflow run on every PR; a monthly workflow checks drift and retrains |

## Architecture

```mermaid
flowchart LR
    subgraph Train["Training (local or CI)"]
        D["Jan 2024 parquet<br/>(DVC-tracked)"] --> P["dvc repro<br/>src/train.py"]
        P --> M["models/model.joblib"]
        P --> ML["MLflow<br/>runs + registry"]
    end
    subgraph Serve["Docker Compose"]
        API["FastAPI<br/>/predict /metrics"] --> PR["Prometheus"] --> G["Grafana"]
    end
    M --> API
    C["Client /<br/>send_sample_requests"] --> API
    API --> L["logs/predictions.jsonl"]
    L --> E["Evidently<br/>drift report"]
    D --> E
    E -- "dataset drift" --> R["Retrain on newer month<br/>challenger vs production"]
    R -- "if better" --> ML
    R -- "if better" --> M
```

| Stage | Tool | Code |
|---|---|---|
| Training code | scikit-learn (DictVectorizer + LinearRegression) | [src/train.py](src/train.py), [src/preprocess.py](src/preprocess.py) |
| Data versioning | DVC | [dvc.yaml](dvc.yaml), [data/*.dvc](data/) |
| Experiment tracking | MLflow (runs, model registry, `production` alias) | [src/tracking.py](src/tracking.py) |
| Automation | GitHub Actions + CML | [.github/workflows/cml.yaml](.github/workflows/cml.yaml) |
| Serving | FastAPI + Docker | [src/api.py](src/api.py), [Dockerfile](Dockerfile) |
| Metrics | Prometheus + Grafana | [monitoring/](monitoring/), [docker-compose.yaml](docker-compose.yaml) |
| Drift | Evidently | [src/generate_report.py](src/generate_report.py) |
| Retraining on drift | Evidently + MLflow + GitHub Actions | [src/retrain_on_drift.py](src/retrain_on_drift.py), [retrain-on-drift.yaml](.github/workflows/retrain-on-drift.yaml) |
| Tests | pytest | [tests/test_api.py](tests/test_api.py) |

## Quick start

```bash
uv sync && cp .env.example .env
uv run dvc repro                                    # train → models/model.joblib + MLflow run
docker compose up -d --build                        # API :8000, Prometheus :9090, Grafana :3000
uv run python -m src.send_sample_requests --n 1000  # replay February trips
uv run python -m src.generate_report                # → reports/drift_report.html
```

**[RUNNING.md](RUNNING.md)** has every step in detail, including all options, the drift demo and how to inspect a CI training run.

## 1. Training and experiment tracking

The notebook logic now lives in importable functions: `get_data` → `preprocess_data` → `split_data` → `train_model`. `uv run dvc repro` runs the pipeline and skips it when neither the data nor the code has changed. Each run:

- Logs parameters, RMSE and the model to MLflow, with tags for the model type, dataset and features.
- Registers a new version of `green-taxi-ride-duration` and moves the `production` alias to it **only if its RMSE beats the current production model**.
- Writes `models/model.joblib` and `reports/train_metrics.json` (RMSE, run ID, version, promotion decision).

![MLflow run with parameters, metrics and tags](assets/screenshots/mlflow_run.png)

![MLflow model registry with the production alias](assets/screenshots/mlflow_registry.png)

## 2. Automated training in CI

On every pull request to `main`, [cml.yaml](.github/workflows/cml.yaml):

1. Installs the locked environment (`uv sync --locked`, Python 3.13).
2. Fetches the January data and runs `dvc repro`, logging to a fresh MLflow store.
3. Runs the API smoke tests against the model it just trained, so a model that breaks the API fails the PR.
4. Uploads `mlflow.db`, `mlruns/`, the model and the metrics as a 30-day artifact, because the runner and its MLflow store are thrown away after the job.
5. Posts the training report on the PR.

![Successful CI run with the MLflow artifact](assets/screenshots/github_actions_run.png)

![CML training report posted on the PR](assets/screenshots/github_cml_comment.png)

## 3. Prediction API

`POST /predict` takes one trip and returns the predicted duration, together with the model and MLflow run that produced it:

```bash
curl -s -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"PULocationID": 74, "DOLocationID": 75, "trip_distance": 1.8}'
# {"duration_minutes": 10.55, "model_name": "green-taxi-ride-duration", "model_run_id": "d001ee50..."}
```

- **Validation:** inputs are checked with Pydantic (zone IDs 1–265, distance between 0 and 100 miles). Invalid input returns `422`; a model failure returns a clean `500`.
- **Prediction log:** every prediction is appended to `logs/predictions.jsonl`. This file is the link between serving and drift monitoring. A failure to write it is logged but never fails the request.
- **Swagger UI:** interactive documentation is at `/docs`.

![Swagger UI with a live /predict call](assets/screenshots/api_predict.png)

## 4. Operational monitoring: Prometheus and Grafana

The API exposes `/metrics`, and Prometheus scrapes it every 5 s. The Grafana data source and dashboard are provisioned from files, so `docker compose up` gives a working dashboard with no manual setup.

| Metric | Answers |
|---|---|
| `api_http_requests_total{method,path,status}` | Throughput and error rate per endpoint |
| `api_http_request_duration_seconds` | Latency (p50 / p95 / p99) |
| `api_predictions_total`, `api_prediction_errors_total` | Successful predictions vs. model failures |
| `api_predicted_duration_minutes` | Distribution of model outputs (live output drift) |
| `api_input_trip_distance_miles` | Distribution of the main input (live input drift) |

The screenshot below covers the drift demo: normal February traffic, then a batch with `trip_distance` ×3 (around 12:17–12:20), then normal traffic again. During the shifted batch, the mean input distance rises from about 2.7 to about 8 miles, and the mean predicted duration from about 14 to about 26 minutes. Both drop back afterwards.

![Grafana dashboard during the drift demo](assets/screenshots/grafana_dashboard.png)

(The latency spike around 12:22 came from the screenshot tooling loading the machine at the same time, not from the API.)

![Prometheus target health](assets/screenshots/prometheus_targets.png)

## 5. Drift monitoring: Evidently

[src/generate_report.py](src/generate_report.py) compares two datasets:

- **Reference:** the January test split, scored by the same model artifact the API serves.
- **Current:** the logged API requests.

It tests `PULocationID`, `DOLocationID`, `trip_distance` and `prediction` for drift, and writes an HTML report. The dataset counts as drifted when **at least 3 of the 4 columns** drift (see [Choosing the drift test](#choosing-the-drift-test)). `--fail-on-drift` exits with code 1, and [section 6](#6-retraining-on-drift) uses the same verdict to trigger retraining.

### Experiment: normal vs. shifted traffic

| Batch | Requests | MAE vs. actual durations | Drifted columns | Dataset drift |
|---|---|---|---|---|
| February trips | 1,500 | 3.45 min | 1/4 (`DOLocationID`) | **No** |
| February trips, `trip_distance` ×3 | 600 | 13.31 min | 4/4 | **Yes** |

![Evidently report: normal February traffic, no dataset drift](assets/screenshots/evidently_drift_normal.png)

![Evidently report: shifted traffic, drift in all columns](assets/screenshots/evidently_drift_shifted.png)

### Interpretation

- **Normal traffic is stable where it matters.** For February, `trip_distance` (normed Wasserstein distance 0.03) and `prediction` (0.03) are far below the 0.1 threshold. Only `DOLocationID` is flagged. With hundreds of rows, chi-square picks up small month-to-month changes in the drop-off zone mix. That is real but harmless, and the 3-of-4 rule keeps the sensitive zone columns from raising a dataset alarm on their own.
- **The shift is caught in inputs and outputs.** `trip_distance` (2.0) and `prediction` (1.81) are about 20 times over the threshold. The model's error grows almost four times, from 3.45 to 13.31 minutes, because the actual durations did not change while the inputs claimed longer trips. In production, ground-truth durations arrive late or never; the drift report flags the problem **without labels**, from the inputs and predictions alone.
- **Grafana and Evidently complement each other.** Grafana shows the shift live, within seconds. Evidently confirms it with statistical tests over full rows and gives a verdict that can drive retraining.

### Choosing the drift test

Evidently's default test for categorical columns (Jensen-Shannon distance) does not work for about 260 taxi zones with a few hundred requests: **a random 300-row sample of the training data itself was flagged as drifted.** The zone columns therefore use chi-square, which accounts for sample size.

| Batch | Jensen-Shannon (default) | Chi-square (used) |
|---|---|---|
| January sample of 300 (control) | drift (false alarm) | no drift |
| February, 300 requests | drift (false alarm) | no drift |
| Shifted, 100 requests | drift | drift |

Chi-square still flags the zone columns for ordinary month-to-month changes in the zone mix, sometimes both at once. The dataset verdict therefore needs **3 of the 4 columns** to drift:

| Batch | Drifted columns | "Half" rule (2 of 4) | Rule used (3 of 4) |
|---|---|---|---|
| Normal February, 300 / 1,000 / 1,500 requests | 1/4 | no | no |
| Normal February, 600 requests | 2/4 (both zones) | drift (false alarm) | no |
| Normal February, 100 requests | 2/4 | drift (false alarm) | no |
| Shifted ×3, 100 / 600 / 1,000 requests | 3–4/4 | drift | drift |

The trade-off is that a shift in distance and predictions alone, with an unchanged zone mix, would not count as dataset drift; the per-column results still show it.

## 6. Retraining on drift

[src/retrain_on_drift.py](src/retrain_on_drift.py) closes the loop:

1. **Check for drift.** It runs the same drift check on the current traffic: either the API prediction log, or a sample of a month's real trips (`--current-month`).
2. **Train a challenger.** If dataset drift is found, it trains a challenger on the newer labelled month. In production, labels such as actual durations arrive later than the requests, so retraining uses the most recent month that has them.
3. **Compare fairly.** It evaluates the challenger *and the current production model* (loaded from the registry's `production` alias) on **the same new test split**. Each model's training RMSE comes from a different month, so comparing those would be unfair.
4. **Promote only a better model.** The challenger always becomes a new registered version, tagged `trigger=drift`, with the drift report attached. Only if it beats production does it get the `production` alias and replace `models/model.joblib`. Restarting the API (`docker compose restart api`) then serves it.

Every run writes its decision to `reports/retrain_decision.json`. In CI, it also appears as the GitHub job summary.

| Run | Drift check | Outcome |
|---|---|---|
| February trips, real | 1/4 columns, no drift | No retraining |
| February trips, `trip_distance` ×3 (simulated) | 3/4 columns, **drift** | Challenger RMSE 5.31 vs production 5.35 on Feb test split, **promoted** |
| API log, after that promotion | 4/4 columns, **drift** | Challenger 5.31 vs production 5.31, **kept production** (no improvement) |

The simulated shift only changes the drift check's input. Retraining always uses the real trips of the newer month, which is why the challenger is a legitimately better model for February, not a model fitted to fake distances.

[.github/workflows/retrain-on-drift.yaml](.github/workflows/retrain-on-drift.yaml) runs this on the 1st of every month and on demand. Its `current_month` input picks the month to check, and `distance_factor` simulates drift. The job trains the January baseline, so `production` exists in its fresh MLflow store, then runs the drift check and possible retraining. It uploads the drift report, the decision and the MLflow store as an artifact.

## Design decisions and limitations

- **The API serves the latest trained model, not the registry's `production` alias.** `dvc repro` always writes the model of the run it just trained, while MLflow keeps the promotion decision. A next step would be to load `models:/green-taxi-ride-duration@production` at API startup.
- **The DVC remote is a local folder.** CI therefore downloads the source parquet directly. A cloud remote (S3/GCS) would let CI use `dvc pull` and guarantee byte-identical data.
- **The CI MLflow store is temporary.** It is kept as a workflow artifact rather than on a shared tracking server.
- **Retraining in CI is a dry run.** The workflow decides and records, but it does not commit the promoted model or deploy it, because there is no shared model store or deployment target. The scheduled run also always checks the month in `current_month`; a real setup would pick the newest published month.
- **The drift threshold is tuned to this data.** Requiring 3 of 4 columns was chosen from the test batches above; a shift that leaves the zone mix unchanged would be missed.
- **Prometheus data is not persisted** between `docker compose down` and `up`.

## Project retrospective

### 1. What steps did I take to complete the project?

Each step was a separate pull request, so the history shows how the system was built up.

1. **Refactored the notebook.** I verified the notebook's baseline, then split it into `load_data`, `preprocess`, `tracking` and `train` modules, with all settings in `config.py`, so training runs with a single command.
2. **Made training reproducible.** I tracked the January parquet with DVC, defined the `train` stage in `dvc.yaml`, and logged every run to MLflow: parameters, RMSE, tags and the model. New versions are registered, and the `production` alias moves only when the RMSE improves.
3. **Automated training.** A GitHub Actions workflow with CML retrains on every pull request and posts the metrics as a PR comment.
4. **Served the model.** A FastAPI service loads the model at startup and exposes `/predict` with a validated request and response schema.
5. **Instrumented the API.** I added Prometheus metrics for traffic, errors and latency, plus histograms of the predictions and of `trip_distance`. Every prediction is written to a JSONL log.
6. **Built the monitoring loop.** A script replays real, unseen February trips, optionally shifted. An Evidently report compares the logged requests with the training data. Docker Compose runs the API, Prometheus and a provisioned Grafana dashboard.
7. **Hardened CI.** I added API smoke tests that run against the freshly trained model, and CI now keeps each MLflow run as a downloadable artifact.
8. **Ran the drift experiment and documented it.** I sent a normal and a shifted batch through the full stack, captured the evidence, and wrote this README and [RUNNING.md](RUNNING.md).
9. **Closed the loop with retraining on drift.** A drift verdict now triggers training on the newer month, a challenger-vs-production comparison on the same test split, and promotion only on improvement. It runs as a monthly GitHub workflow.

### 2. What challenges did I face?

- **False drift alarms.** Evidently's default categorical test flagged a random sample of the *training data itself* as drifted, because about 260 taxi zones are too sparse for a few hundred requests. I measured the false-alarm rate against January-vs-January controls, switched the zone columns to chi-square, and require 3 of the 4 columns to drift. When I wired the drift check to retraining, a normal 600-request batch still had *both* zone columns flagged, which met the original "half of the columns" rule. Tabulating every test batch showed that 3 of 4 separates normal from shifted traffic in all of them.
- **Errors that never showed up in Grafana.** Prometheus's `rate()` misses a counter's first jump when the series doesn't exist until the first error. The first 422s therefore showed a 0% error rate. The fix was to create the error series at zero when the API starts.
- **A dashboard that never drew its charts.** A 5-second auto-refresh cancelled queries that took longer than 5 seconds under load, so the time-series panels stayed empty. Raising the refresh to 10 seconds fixed it, but finding it took reading Grafana's server logs, not the UI.
- **CI without access to the data or the tracking server.** The DVC remote is a local folder, so CI downloads the source parquet instead. The MLflow store on the runner is thrown away after each job, so I upload it as an artifact to keep evidence of each training run.
- **A malformed CML comment.** The metrics JSON has no trailing newline, so the closing code fence landed on the same line and the code block swallowed the rest of the comment. It was a small bug that was only visible on GitHub.
- **Scope of the model.** `trip_distance` is only known after the ride, so the model can't be used at pickup time. I kept the project framed as historical replay and say so explicitly.

### 3. What would I do differently with more time?

- **Serve the model the registry chose.** Load `models:/green-taxi-ride-duration@production` at API startup instead of the latest DVC output, so the promotion decision actually controls what is served.
- **Deploy what the retraining loop promotes.** The monthly workflow already decides; with a shared MLflow server, it could promote in the real registry, and the API could reload `@production` without a restart.
- **Monitor model quality, not only drift.** Join the actual durations to the prediction log once they arrive, and track live RMSE next to the drift scores.
- **Use shared infrastructure.** A cloud DVC remote (S3/GCS), so CI can use `dvc pull` with byte-identical data, and a persistent MLflow tracking server instead of per-run artifacts.
- **Alert, don't just display.** Add Grafana or Prometheus alert rules on error rate, latency and the live drift signals, and keep Prometheus data between restarts.
- **Monitor drift continuously.** Run Evidently over sliding windows and push the drift scores to Prometheus, so statistical drift shows on the same dashboard as the operational metrics.
- **Build a pickup-time model.** Replace the measured `trip_distance` with features known at pickup (zone-to-zone distance, time of day, weekday) and compare it against more expressive models, such as gradient boosting.

## Project structure

```text
.
├── .github/workflows/
│   ├── cml.yaml                     # CI: train, test, store MLflow run, PR report
│   └── retrain-on-drift.yaml        # monthly drift check + retraining
├── data/                            # DVC-tracked parquet (.dvc metadata in git)
├── monitoring/
│   ├── prometheus.yaml              # scrape config
│   └── grafana/                     # provisioned data source + dashboard
├── src/
│   ├── config.py                    # paths, features, MLflow settings
│   ├── load_data.py                 # download/read monthly parquet
│   ├── preprocess.py                # duration target, filters, split
│   ├── tracking.py                  # MLflow experiment setup
│   ├── train.py                     # train, log, register, promote
│   ├── api.py                       # FastAPI: /predict, /health, /metrics
│   ├── send_sample_requests.py      # replay real (optionally shifted) trips
│   ├── generate_report.py           # Evidently drift report
│   └── retrain_on_drift.py          # drift check -> retrain -> compare -> promote
├── tests/test_api.py                # API smoke tests
├── assets/screenshots/              # images used in this README
├── Dockerfile, docker-compose.yaml  # API + Prometheus + Grafana
├── dvc.yaml, dvc.lock               # training pipeline
├── RUNNING.md                       # detailed run guide
└── 01-train-ml-model.ipynb          # original notebook this was refactored from
```
