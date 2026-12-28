# Model Card — `bike-demand` (`@production`)

## 1. Model Overview

- **Model name:** `bike-demand` (MLflow Registry alias: `@production`, version `1`)
- **Algorithm:** Gradient Boosting Regressor (`boosting`, scikit-learn)
- **Task:** Hourly bike-sharing demand forecasting (regression, target `cnt`)
- **Platform:** Self-Healing ML Platform (`aiops-mlops-selfhealing`)
- **Input features (12):** `season`, `yr`, `mnth`, `hr`, `holiday`, `weekday`, `workingday`, `weathersit`, `temp`, `atemp`, `hum`, `windspeed`
- **Serving endpoint:** `POST /predict` (FastAPI + Prometheus metrics on `/metrics`)

## 2. Intended Use & Out-of-Scope Uses

**Intended use:**
- Operational forecasting of hourly bike demand for capacity planning and self-healing MLOps/AIOps demonstrations.
- Real-time inference behind a monitored API with automated drift detection, health probes, and controlled remediation (`reload_model` / `rollback_model`).

**Out-of-scope uses:**
- Safety-critical decisions, financial pricing guarantees, or cities/seasons outside the historical UCI Bike Sharing distribution without retraining.
- Long-horizon forecasting without lagged features or periodic retraining.

## 3. Data & Temporal Split

Dataset: **UCI Bike Sharing Dataset** (`hour.csv`, `17,379` rows, `2011-01-01` to `2012-12-31`, `165` missing hours). Data integrity is tracked via SHA-256 hashes in [`docs/data_manifest.json`](data_manifest.json).

Strict chronological split (no random shuffling, no target leakage):

| Split | Rows | Mean Demand | Median Demand | Mean Temp | Mean Humidity | Purpose |
|---|---:|---:|---:|---:|---:|---|
| `train` | 10,821 | 148.59 | 113.0 | 0.461 | 0.633 | Model fitting |
| `valid` | 2,182 | 262.57 | 232.0 | 0.586 | 0.578 | Model selection |
| `test` | 2,208 | 288.35 | 255.0 | 0.696 | 0.633 | Final promotion gate |
| `drift_sim` | 2,168 | 219.20 | 172.0 | 0.387 | 0.643 | Drift simulation (`Evidently` / PSI) |

Anomaly detector benchmark dataset: **NAB (`realAWSCloudwatch`)** — `17` series, `67,740` points, `30` labeled anomaly windows.

## 4. Evaluation Results

### Demand Forecasting (Validation Set)

Source: [`docs/model_comparison.csv`](model_comparison.csv).

| Model | Valid MAE | Valid RMSE | Train MAE | Train RMSE |
|---|---:|---:|---:|---:|
| `baseline_profile` | 122.706 | 165.720 | — | — |
| `baseline_last_week` | 61.344 | 106.145 | — | — |
| `ridge` | 106.262 | 134.882 | 54.761 | 76.974 |
| **`boosting` (champion)** | **35.944** | **59.027** | **14.927** | **23.651** |
| `ridge_lags` | 62.695 | 88.226 | 39.030 | 59.081 |
| `boosting_lags` | 40.264 | 63.166 | 15.071 | 23.470 |

### Promotion Gate (Test Set)

Source: [`models/model_metadata.json`](../models/model_metadata.json) (`passes_gate: true`).

| Model | Test MAE | Test RMSE |
|---|---:|---:|
| **`boosting` (champion)** | **37.877** | **59.723** |
| `baseline_last_week` | 55.998 | 97.892 |
| `baseline_profile` | 125.538 | 168.551 |

### Anomaly Detector Benchmark (NAB)

Source: [`docs/detector_benchmark.json`](detector_benchmark.json).

| Detector | Event Recall | Point Precision | False Alarms / Day | Median Delay (min) |
|---|---:|---:|---:|---:|
| `static_threshold` | 0.567 | 0.181 | 0.580 | 505.0 |
| **`rolling_zscore` (active)** | **0.400** | **0.545** | **0.210** | **505.0** |
| `isolation_forest` | 0.467 | 0.361 | 1.125 | 505.0 |

`rolling_zscore` was selected for the live self-healing controller because it achieves the highest precision (`0.545`) and lowest false-alarm rate (`0.210`/day), minimizing unnecessary remediation flaps.

## 5. Monitoring & Self-Healing

- **API telemetry:** request count, error rate, p95 latency, and prediction distribution exported on `/metrics` and scraped by Prometheus every `5s`.
- **Self-healing loop (`configs/healing.yaml`):** checks `/health`, `/ready`, and Prometheus metrics every `15s`; debounces with `min_consecutive_anomalies: 2`; enforces `cooldown_seconds: 60` and `max_actions_per_hour: 4`; executes `reload_model` or `rollback_model`.
- **Data drift monitoring:** `make drift` compares reference vs. `drift_sim` blocks using Population Stability Index (PSI) and mean shift (plus **Evidently** HTML/JSON report when `evidently` is installed) and writes [`docs/drift_summary.json`](drift_summary.json).

## 6. Limitations, Risks & Ethical Considerations

- **Temporal & seasonal shift:** mean demand rose from `148.59` (`train`) to `288.35` (`test`), and temperature shifted from `0.696` (`test`) to `0.387` (`drift_sim`). Unseen weather extremes or ridership growth require scheduled retraining.
- **Overfitting gap:** `train` MAE (`14.93`) vs. `valid` MAE (`35.94`) reflects year-over-year level shift captured partially by `yr` and non-stationary demand.
- **Fairness / privacy:** dataset contains aggregated hourly counts and weather/calendar signals with no personal identifiable information (PII).

## 7. Governance & Maintenance

- **CI/CD:** automated quality, hygiene, and test checks in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml); Azure Container Apps deployment blueprint in [`infra/azure/main.bicep`](../infra/azure/main.bicep) and [`.github/workflows/cd-azure.yml`](../.github/workflows/cd-azure.yml).
- **Review triggers:** retrain and update this Model Card whenever test MAE degrades > 15% vs. baseline gate, `drift_sim` / production drift exceeds PSI `>= 0.25` across key features, or input schema changes.
