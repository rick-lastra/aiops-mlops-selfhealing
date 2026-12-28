# Self-Healing ML Platform: AIOps + MLOps

A demand prediction API that monitors itself, detects failures and model degradation,
and applies a controlled fix.

**Status:** Phase 6 of 6 — Azure deployment blueprint, CI/CD, Evidently drift monitoring, Model Card, and hygiene rules.

## Quickstart (Linux / WSL)

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), Docker with Compose v2, make.

```bash
make setup         # install dependencies and create .env
make check         # format, lint, hygiene and test
make hygiene       # verify secrets, artifacts, Docker and evidence rules
make data          # download Bike Sharing and NAB
make eda           # data summary in docs/
make up            # build and start Prometheus, Grafana, MLflow, API and healer
make health        # check all services including API /health, /ready and healer metrics
make predict-smoke # send a sample prediction request
make heal-once     # run one dry-run self-healing check locally
make train         # compare models and register the champion
make detectors     # benchmark anomaly detectors on NAB
make drift         # compute data drift summary (PSI + Evidently HTML if installed)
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

### Phase 6 — Azure, CI/CD, Evidently & Model Card

- **Azure deployment blueprint:** [`infra/azure/main.bicep`](infra/azure/main.bicep) provisions ACR (`adminUserEnabled: false`), Log Analytics, and Azure Container Apps for `api` (HTTPS, `/health` & `/ready` probes) and `healer` (internal metrics, single replica). See [`infra/azure/README.md`](infra/azure/README.md).
- **CI/CD:** [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs lint, hygiene, and tests on every push/PR; [`.github/workflows/cd-azure.yml`](.github/workflows/cd-azure.yml) builds/pushes to ACR and updates Container Apps via OIDC (`AZURE_ENABLED=true`).
- **Drift monitoring (Evidently + PSI):** `make drift` runs [`scripts/run_drift_report.py`](scripts/run_drift_report.py) comparing `test` vs. `drift_sim`, writing [`docs/drift_summary.json`](docs/drift_summary.json) (and `docs/drift_report.html` when `evidently` is installed via `uv add evidently`).
- **Model Card:** [`docs/model_card.md`](docs/model_card.md) documents `bike-demand@production` metrics, temporal splits, detector trade-offs, limitations, and governance triggers.

### Repository Hygiene (`scripts/check_hygiene.py`)

Automated checks run via `make hygiene` and in GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)):

- **Secrets & environment**: `.env` is gitignored and never tracked; `.env.example` documents `GRAFANA_ADMIN_USER`, `GRAFANA_ADMIN_PASSWORD`, and `ADMIN_TOKEN` with placeholder values only; tracked text files are scanned for common key/token patterns.
- **Artifacts & build context**: `.gitignore` and `.dockerignore` exclude local data, caches, virtualenvs, heavy model binaries (`*.joblib`, `*.pkl`, `*.pt`, `*.onnx`), databases, and runtime logs (`docs/healing_events.jsonl`); tracked files must stay under 512 KB.
- **Container hardening**: `Dockerfile` and `docker-compose.yml` pin all image tags (no `:latest`), define healthchecks on every service, and bind ports strictly to `127.0.0.1`.
- **Evidence integrity**: every screenshot referenced in `README.md` exists in `docs/capturas/` as a valid non-empty PNG, with no orphaned screenshots.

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

### Phase 6 — Azure, CI/CD & Hygiene

| View | Capture |
|---|---|
| `make check` (format, lint, hygiene & tests) | ![Phase 6 Make Check](docs/capturas/fase6-make-check.png) |
| GitHub Actions CI (`quality` job) | ![Phase 6 GitHub Actions](docs/capturas/fase6-github-actions.png) |
| Azure Resource Group (`rg-selfhealing-dev`) | ![Phase 6 Azure Resources](docs/capturas/fase6-azure-resources.png) |
| Azure Deployment & Resource Summary | ![Phase 6 Azure Deployment](docs/capturas/fase6-azure-deployment.png) |

## Resumen en español

Plataforma que vigila una API de predicción de demanda, detecta fallos y degradación
del modelo, y aplica una corrección controlada.
