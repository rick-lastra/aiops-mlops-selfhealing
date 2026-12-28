# Self-Healing ML Platform: AIOps + MLOps

A demand prediction API that monitors itself, detects failures and model degradation,
and applies a controlled fix.

**Status:** Phase 4 of 5, FastAPI serving, Prometheus metrics and Grafana dashboard.

## Quickstart (Linux / WSL)

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), Docker with Compose v2, make.

```bash
make setup         # install dependencies and create .env
make check         # format, lint and test
make data          # download Bike Sharing and NAB
make eda           # data summary in docs/
make up            # build and start Prometheus, Grafana, MLflow and API
make health        # check all services including API /health and /ready
make predict-smoke # send a sample prediction request
make train         # compare models and register the champion
make detectors     # benchmark anomaly detectors on NAB
```

| Service | URL |
|---|---|
| API | http://localhost:8000 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |
| MLflow | http://localhost:5000 |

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

## Resumen en español

Plataforma que vigila una API de predicción de demanda, detecta fallos y degradación
del modelo, y aplica una corrección controlada.
