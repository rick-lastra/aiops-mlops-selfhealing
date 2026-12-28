# Self-Healing ML Platform: AIOps + MLOps

A demand prediction API that monitors itself, detects failures and model degradation,
and applies a controlled fix.

**Status:** Phase 3 of 5, demand models, MLflow registry and anomaly detector benchmark.

## Quickstart (Linux / WSL)

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), Docker with Compose v2, make.

```bash
make setup     # install dependencies and create .env
make check     # format, lint and test
make data      # download Bike Sharing and NAB
make eda       # data summary in docs/
make up        # start Prometheus, Grafana and MLflow
make health
make train     # compare models and register the champion
make detectors # benchmark anomaly detectors on NAB
```

| Service | URL |
|---|---|
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |
| MLflow | http://localhost:5000 |

## Resumen en español

Plataforma que vigila una API de predicción de demanda, detecta fallos y degradación
del modelo, y aplica una corrección controlada.
