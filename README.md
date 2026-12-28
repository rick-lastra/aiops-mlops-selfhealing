# Self-Healing ML Platform: AIOps + MLOps

A demand prediction API that monitors itself, detects failures and model degradation,
and applies a controlled fix.

**Status:** Phase 5 of 5, controlled self-healing loop (monitor, detect, decide, remediate, verify).

## Quickstart (Linux / WSL)

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), Docker with Compose v2, make.

```bash
make setup         # install dependencies and create .env
make check         # format, lint and test
make data          # download Bike Sharing and NAB
make eda           # data summary in docs/
make up            # build and start Prometheus, Grafana, MLflow, API and healer
make health        # check all services including API /health, /ready and healer metrics
make predict-smoke # send a sample prediction request
make heal-once     # run one dry-run self-healing check locally
make train         # compare models and register the champion
make detectors     # benchmark anomaly detectors on NAB
```

| Service | URL |
|---|---|
| API | http://localhost:8000 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |
| MLflow | http://localhost:5000 |
| Healer metrics | http://localhost:9100/metrics |

### Self-Healing Loop (`src/selfhealing/healing/`)

Configured via [`configs/healing.yaml`](configs/healing.yaml):

1. **Monitor** (`monitor.py`): probes `/health` and `/ready`, queries Prometheus for request rate, error rate, p95 latency, and mean predicted demand.
2. **Decide** (`policy.py`): combines hard health checks with causal `rolling_zscore` anomaly detection (reused from Phase 3) and debouncing (`min_consecutive_anomalies`).
3. **Guardrails**: enforces `cooldown_seconds` and `max_actions_per_hour` so remediation cannot flap or loop uncontrollably.
4. **Remediate & Verify** (`remediator.py`): executes `reload_model` (`POST /admin/reload`) or `rollback_model` (moves MLflow alias back to the previous version, reloads the API, and verifies `/ready`).
5. **Audit & Telemetry** (`loop.py`): exposes `healer_*` Prometheus metrics (with a dedicated **Self-Healing Controller** Grafana dashboard) and appends structured JSONL events to `docs/healing_events.jsonl`.

### API Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness probe |
| `GET` | `/ready` | Readiness probe (200 only when model is loaded) |
| `POST` | `/predict` | Predict hourly bike demand (`bike-demand@production`) |
| `POST` | `/admin/reload` | Reload active model alias from MLflow (`X-Admin-Token` if configured) |
| `GET` | `/metrics` | Prometheus metrics |

## Evidence / Evidencias

### Phase 1 — Local Observability Stack

| View | Capture |
|---|---|
| Docker Desktop Containers | ![Phase 1 Docker Desktop](docs/capturas/fase1-docker-desktop.png) |
| Services Healthy Check | ![Phase 1 Services Healthy](docs/capturas/fase1-servicios-healthy.png) |

### Phase 3 — Experiment Tracking & Registry

| View | Capture |
|---|---|
| MLflow Runs Comparison | ![Phase 3 MLflow Runs](docs/capturas/fase3-mlflow-runs.png) |

### Phase 4 — Serving & Observability

| View | Capture |
|---|---|
| Docker Desktop Containers (`api` + stack) | ![Phase 4 Docker Desktop](docs/capturas/fase4-docker-desktop.png) |
| FastAPI Swagger UI | ![API Swagger](docs/capturas/fase4-api-swagger.png) |
| Prometheus Targets (`api` UP) | ![Prometheus Targets](docs/capturas/fase4-prometheus-targets.png) |
| Grafana API Overview Dashboard | ![Grafana Dashboard](docs/capturas/fase4-grafana-dashboard.png) |
| Health & Smoke Test | ![Health and Smoke](docs/capturas/fase4-health-smoke.png) |

### Phase 5 — Self-Healing Loop

| View | Capture |
|---|---|
| Prometheus Targets (`api`, `healer`, `prometheus` UP) | ![Phase 5 Prometheus Targets](docs/capturas/fase5-prometheus-targets.png) |
| Grafana Self-Healing Controller Dashboard | ![Phase 5 Grafana Healer](docs/capturas/fase5-grafana-healer.png) |

## Resumen en español

Plataforma que vigila una API de predicción de demanda, detecta fallos y degradación
del modelo, y aplica una corrección controlada.
