# Self-Healing ML Platform: AIOps + MLOps

Plataforma de predicción de demanda horaria de bicicletas que monitorea su propia salud, detecta fallos y degradación estadística, y ejecuta remediación controlada (`reload_model` / `rollback_model`) con trazabilidad completa.

[![CI](https://github.com/rick-lastra/aiops-mlops-selfhealing/actions/workflows/ci.yml/badge.svg)](https://github.com/rick-lastra/aiops-mlops-selfhealing/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6+-F7931E?logo=scikitlearn&logoColor=white)
![MLflow 3.19.0](https://img.shields.io/badge/MLflow-3.19.0-0194E2?logo=mlflow&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-v3.13.7-E6522C?logo=prometheus&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-13.4.0-F46800?logo=grafana&logoColor=white)
![Azure Container Apps](https://img.shields.io/badge/Azure-Container%20Apps%20(IaC)-0078D4?logo=microsoftazure&logoColor=white)

> **Estado de despliegue:** Blueprint de infraestructura en Azure Container Apps validado y probado ([`infra/azure/main.bicep`](infra/azure/main.bicep)); el grupo de recursos se elimina tras las capturas para mantener costo \$0 en reposo (ver [`infra/azure/README.md`](infra/azure/README.md)).

---

## 1. Resumen ejecutivo e impacto de negocio

En producción, los modelos de pronóstico de demanda suelen degradarse en silencio por cambios estacionales, drift de covariables o fallos de carga en el registro de modelos. Esta plataforma combina un pipeline MLOps reproducible (validación por contrato, split cronológico sin fuga de datos, tracking en MLflow y puerta de promoción) con un bucle AIOps de autorreparación que vigila la API, evalúa anomalías causales con `rolling_zscore`, aplica guardrails anti-flapping (`cooldown` y cuota por hora) y revierte o recarga el alias `@production` de forma auditable.

| KPI / Indicador | Valor medido | Fuente versionada |
|---|---:|---|
| Champion MAE (`test`, `boosting`) | **37.877** (vs. `55.998` `baseline_last_week`, `125.538` `baseline_profile`) | [`models/model_metadata.json`](models/model_metadata.json) |
| Reducción de MAE vs. baseline estacional (`test`) | **−32.4%** (`55.998` → `37.877`) | [`models/model_metadata.json`](models/model_metadata.json) |
| Puerta de promoción (`passes_gate`) | **`true`** (`bike-demand@production` v1) | [`models/model_metadata.json`](models/model_metadata.json) |
| Precisión de detector activo (`rolling_zscore`, NAB) | **0.545** (`0.210` falsas alarmas/día) | [`docs/detector_benchmark.json`](docs/detector_benchmark.json) |
| Drift detectado (`test` → `drift_sim`, PSI ≥ 0.2) | **3 / 12 features** (`mnth`, `temp`, `atemp`) | [`docs/drift_summary.json`](docs/drift_summary.json) |
| Guardrails del healer | `cooldown=60s`, `max_actions/h=4`, `min_consecutive=2` | [`configs/healing.yaml`](configs/healing.yaml) |

### Tabla de contenidos

- [1. Resumen ejecutivo e impacto de negocio](#1-resumen-ejecutivo-e-impacto-de-negocio)
- [2. Guía rápida (FAQ)](#2-guía-rápida-faq)
- [3. Arquitectura del sistema](#3-arquitectura-del-sistema)
- [4. Stack tecnológico y estructura del repositorio](#4-stack-tecnológico-y-estructura-del-repositorio)
- [5. Decisiones de ingeniería y trade-offs](#5-decisiones-de-ingeniería-y-trade-offs)
- [6. Evaluación, resultados y comparativa](#6-evaluación-resultados-y-comparativa)
- [7. Evidencia de ejecución y observabilidad](#7-evidencia-de-ejecución-y-observabilidad)
- [8. Requisitos previos y reproducción paso a paso](#8-requisitos-previos-y-reproducción-paso-a-paso)
- [9. Interfaz de uso y contrato de entrada/salida](#9-interfaz-de-uso-y-contrato-de-entradasalida)
- [10. Despliegue, CI/CD, monitoreo y gobernanza](#10-despliegue-cicd-monitoreo-y-gobernanza)
- [11. Autor y créditos](#11-autor-y-créditos)

---

## 2. Guía rápida (FAQ)

| Pregunta | Respuesta |
|---|---|
| ¿Cómo arranco el entorno local? | Ejecuta `make setup` para instalar dependencias con `uv` y crear `.env` desde `.env.example`, luego `make up` para levantar el stack completo en Docker Compose. |
| ¿Dónde configuro secretos y umbrales? | Secretos locales en `.env` (`GRAFANA_ADMIN_USER`, `GRAFANA_ADMIN_PASSWORD`, `ADMIN_TOKEN`). Parámetros de datos, modelo, detectores y remediación en `configs/*.yaml`. |
| ¿Cómo ejecuto el pipeline de datos, entrenamiento y drift? | En orden: `make data`, `make eda`, `make train`, `make detectors` y `make drift`. |
| ¿Cómo valido formato, lint, higiene y pruebas? | Ejecuta `make check` (corre `format`, `lint`, `hygiene` y `test` en secuencia). |
| ¿Cómo accedo a la API, Swagger, MLflow, Prometheus, Grafana y Healer? | API: `http://localhost:8000` (Swagger en `/docs`), MLflow: `http://localhost:5000`, Prometheus: `http://localhost:9090`, Grafana: `http://localhost:3000`, Healer metrics: `http://localhost:9100/metrics`. |
| ¿Cómo pruebo el ciclo de self-healing sin aplicar cambios reales? | Ejecuta `make heal-once` (modo `--once --dry-run` sobre `configs/healing.yaml`). |
| ¿Cómo verifico que el servicio está listo para inferencia? | `make health` consulta `/health`, `/ready` (`200` solo con modelo cargado), Prometheus, Grafana, MLflow y métricas del healer. |

---

## 3. Arquitectura del sistema

```mermaid
flowchart LR
    subgraph Ingesta["1. Ingesta y Contratos"]
        D1["UCI Bike Sharing\n(hour.csv)"]
        D2["NAB AWS Cloudwatch\n(17 series)"]
        C1["validate_bike()\nassert_no_leakage()"]
        M1["docs/data_manifest.json\n(SHA-256)"]
        D1 --> C1
        D1 --> M1
        D2 --> M1
    end

    subgraph FeaturesModel["2. Features, Modelado y Benchmark"]
        SP["Split cronológico\ntrain / valid / test / drift_sim"]
        F1["features.py\n(12 variables + lags)"]
        TR["train.py\nBaselines vs. Ridge vs. Boosting"]
        DET["evaluate_detectors.py\nstatic / rolling_zscore / IForest"]
        C1 --> SP --> F1 --> TR
        D2 --> DET
    end

    subgraph Tracking["3. Tracking y Registry"]
        MLF["MLflow 3.19.0\nbike-demand@production (v1)"]
        ART["model_metadata.json\nmodel_comparison.csv\ndetector_benchmark.json"]
        TR --> MLF
        TR --> ART
        DET --> ART
    end

    subgraph ServingObs["4. Serving, Observabilidad y Self-Healing"]
        API["FastAPI (:8000)\n/health /ready /predict /admin/reload /metrics"]
        PROM["Prometheus v3.13.7 (:9090)"]
        GRAF["Grafana 13.4.0 (:3000)\nAPI + Self-Healing Dashboards"]
        HEAL["Healer Loop (:9100)\nMonitor → Policy → Guardrails → Remediate"]
        MLF -->|"alias @production"| API
        API --> PROM --> GRAF
        PROM --> HEAL
        HEAL -->|"POST /admin/reload o rollback"| API
        HEAL -.->|"move alias"| MLF
        HEAL --> PROM
    end

    subgraph Fase6["5. Fase 6: CI/CD, Drift, Gobernanza e Infra"]
        DRIFT["run_drift_report.py\nPSI + Evidently HTML opcional"]
        CI["GitHub Actions ci.yml\nlint + hygiene + pytest"]
        CD["cd-azure.yml (OIDC)\nACR → Container Apps (api + healer)"]
        GOV["docs/model_card.md\nscripts/check_hygiene.py"]
        SP --> DRIFT
        CI --> CD
    end
```

---

## 4. Stack tecnológico y estructura del repositorio

| Capa | Tecnologías | Propósito |
|---|---|---|
| Lenguaje y empaquetado | Python `3.12`, `uv` (`uv.lock`), `Makefile` | Entorno determinista, resolución rápida y comandos unificados |
| Datos y contratos | `pandas`, `pyyaml`, SHA-256 manifest | Validación de esquema/rangos, split temporal y trazabilidad de origen |
| Modelado y detección | `scikit-learn` (`HistGradientBoosting` / `Ridge` / `IsolationForest`) | Pronóstico de demanda y benchmark causal de detectores |
| Tracking y registro | `mlflow-skinny==3.19.0`, `ghcr.io/mlflow/mlflow:v3.19.0` | Registro de experimentos, artefactos y alias `@production` |
| Serving | `FastAPI`, `Uvicorn`, `Pydantic v2`, `pydantic-settings` | API REST tipada con probes `/health`, `/ready` y `/admin/reload` |
| Observabilidad y AIOps | `prometheus-client`, Prometheus `v3.13.7`, Grafana `13.4.0` | Telemetría en tiempo real, dashboards provisionados y loop `healer` |
| Drift | PSI nativo (`docs/drift_summary.json`) + soporte `Evidently` | Detección de cambio de distribución entre `test` y `drift_sim` |
| Calidad y CI/CD | `ruff`, `pytest`, `httpx`, GitHub Actions, `check_hygiene.py` | Formato, lint, pruebas y control de secretos/artefactos/evidencias |
| Contenedores y cloud | Docker (`python:3.12-slim`), Compose v2, Azure Bicep | Stack local endurecido y blueprint Azure Container Apps con OIDC |

```text
aiops-mlops-selfhealing/
├── .github/workflows/
│   ├── ci.yml                     # Lint, hygiene y pytest en push/PR a main
│   └── cd-azure.yml               # Build en ACR y update de Container Apps vía OIDC
├── configs/                       # Parámetros declarativos (sin hardcodeo)
│   ├── data.yaml                  # URLs, split cronológico y commit fijado de NAB
│   ├── model.yaml                 # Hiperparámetros y alias @production
│   ├── detector.yaml              # Umbrales fijados antes de evaluar NAB
│   └── healing.yaml               # Intervalos, cooldown y cuota de remediación
├── docs/
│   ├── capturas/                  # Evidencias PNG referenciadas en README.md
│   ├── data_manifest.json         # Hashes SHA-256 de datasets crudos
│   ├── detector_benchmark.json    # Benchmark de detectores en NAB
│   ├── drift_summary.json         # Reporte PSI (test vs. drift_sim)
│   ├── eda_summary.json           # Resumen estadístico por bloque temporal
│   ├── model_card.md              # Gobernanza del modelo bike-demand@production
│   └── model_comparison.csv       # Comparativa de modelos en train y valid
├── infra/azure/
│   ├── main.bicep                 # ACR, Managed Identity (AcrPull), Log Analytics y Apps
│   └── README.md                  # Guía de configuración OIDC y Opciones A/B
├── models/
│   └── model_metadata.json        # Métricas de promoción y versión champion
├── monitoring/
│   ├── grafana/provisioning/      # Datasource y dashboards provisionados
│   └── prometheus/prometheus.yml  # Targets de scraping (api, healer, prometheus)
├── scripts/                       # Entrypoints CLI invocados desde Makefile
│   ├── check_hygiene.py           # Auditoría de secretos, binarios, Docker y PNGs
│   ├── download_data.py
│   ├── eda_summary.py
│   ├── evaluate_detectors.py
│   ├── run_drift_report.py
│   ├── run_healer.py
│   └── train.py
├── src/selfhealing/               # Paquete principal
│   ├── config.py
│   ├── data/                      # Contratos, descarga, NAB y split temporal
│   ├── detection/                 # Detectores causales y evaluación
│   ├── healing/                   # monitor, policy, remediator y loop
│   ├── models/                    # features y entrenamiento
│   ├── monitoring/                # Cálculo de drift (PSI)
│   └── serving/                   # FastAPI app, loader, metrics y schemas
├── tests/                         # Pruebas unitarias, smoke e higiene
├── data/                          # [IGNORADO en git] Datos descargados localmente
├── .env                           # [IGNORADO en git] Secretos locales
├── .env.example                   # Plantilla con placeholders seguros
├── Dockerfile                     # Imagen multi-stage con uv:0.7 y python:3.12-slim
├── docker-compose.yml             # Stack local (127.0.0.1, tags fijados, healthchecks)
├── Makefile                       # Interfaz unificada de operación
├── pyproject.toml                 # Dependencias y config de ruff/pytest
└── uv.lock                        # Lockfile reproducible
```

> **Elementos excluidos de Git (`.gitignore`):** `.env`, `.venv/`, `data/*`, `mlflow.db`, `mlruns/`, `mlartifacts/`, `logs/`, `backups/`, `docs/healing_events.jsonl`, `docs/drift_report.html` y binarios pesados de modelos (`*.joblib`, `*.pkl`, `*.pt`, `*.onnx`).

---

## 5. Decisiones de ingeniería y trade-offs

- **Prevención de data leakage y contratos estrictos:** `src/selfhealing/data/contracts.py` bloquea `casual`, `registered` y `cnt` mediante `assert_no_leakage()` porque `casual + registered == cnt`. Además, el split es estrictamente cronológico (`train_end: 2012-03-31`, `valid_end: 2012-06-30`, `test_end: 2012-09-30`, `drift_sim` posterior) para simular producción real sin mezcla aleatoria.
- **Contrato de inferencia cerrado (`extra="forbid"`):** `PredictRequest` en `src/selfhealing/serving/schemas.py` valida tipos y rangos exactos contra `RANGES`, rechazando campos desconocidos o fuera de dominio antes de ejecutar inferencia.
- **Selección del champion sin complejidad innecesaria:** En validación, `boosting` (`MAE=35.944`) superó a `boosting_lags` (`MAE=40.264`), por lo que el modelo servido utiliza las 12 features exógenas sin depender de una ventana de lags en tiempo real, reduciendo latencia y acoplamiento de estado.
- **Elección del detector por precisión operacional:** En `rolling_zscore` vs. `static_threshold` e `isolation_forest`, se priorizó `rolling_zscore` por lograr la mayor precisión puntual (`0.545`) y menor tasa de falsas alarmas (`0.210`/día), evitando *flapping* en la remediación automática.
- **Guardrails de autorreparación:** El controlador (`configs/healing.yaml`) exige `min_consecutive_anomalies: 2`, espera `cooldown_seconds: 60` entre acciones y limita a `max_actions_per_hour: 4`. Además, `healer` corre con una sola réplica (`min=1, max=1`) en Azure para evitar bucles de remediación concurrentes.
- **Higiene, seguridad y costos:** Imágenes Docker con tags fijados (sin `:latest`), puertos en `127.0.0.1`, `adminUserEnabled: false` en ACR, autenticación OIDC + Managed Identity (`AcrPull`) sin llaves estáticas, y tamaño máximo de archivo versionado de 512 KB verificado por `scripts/check_hygiene.py`.

---

## 6. Evaluación, resultados y comparativa

### 6.1 Distribución temporal de datos (`docs/eda_summary.json`)

Dataset principal: **UCI Bike Sharing (`hour.csv`)** — `17,379` registros (`2011-01-01 00:00:00` a `2012-12-31 23:00:00`, `165` horas faltantes). Dataset de anomalías: **NAB (`realAWSCloudwatch`)** — `17` series, `67,740` puntos, `6,312` puntos anómalos, `30` ventanas etiquetadas.

| Bloque | Filas | Demanda media | Demanda mediana | Temp media | Humedad media |
|---|---:|---:|---:|---:|---:|
| `train` | 10,821 | 148.59 | 113.0 | 0.461 | 0.633 |
| `valid` | 2,182 | 262.57 | 232.0 | 0.586 | 0.578 |
| `test` | 2,208 | 288.35 | 255.0 | 0.696 | 0.633 |
| `drift_sim` | 2,168 | 219.20 | 172.0 | 0.387 | 0.643 |

### 6.2 Comparativa de pronóstico de demanda (`docs/model_comparison.csv`)

| Modelo | Valid MAE | Valid RMSE | Train MAE | Train RMSE |
|---|---:|---:|---:|---:|
| `baseline_profile` | 122.706 | 165.720 | — | — |
| `baseline_last_week` | 61.344 | 106.145 | — | — |
| `ridge` | 106.262 | 134.882 | 54.761 | 76.974 |
| **`boosting` (champion)** | **35.944** | **59.027** | **14.927** | **23.651** |
| `ridge_lags` | 62.695 | 88.226 | 39.030 | 59.081 |
| `boosting_lags` | 40.264 | 63.166 | 15.071 | 23.470 |

### 6.3 Puerta de promoción en `test` (`models/model_metadata.json`)

Champion registrado: **`boosting`** (`bike-demand@production`, versión `1`, `passes_gate: true`).

| Modelo | Test MAE | Test RMSE |
|---|---:|---:|
| **`boosting` (champion)** | **37.877** | **59.723** |
| `baseline_last_week` | 55.998 | 97.892 |
| `baseline_profile` | 125.538 | 168.551 |

### 6.4 Benchmark de detectores de anomalías en NAB (`docs/detector_benchmark.json`)

Configuración fijada antes de evaluar: `calibration_fraction=0.15`, `window=288`, `static_k=3.0`, `zscore_threshold=4.0`, `forest_quantile=0.995`, `min_consecutive=2`, `seed=42`.

| Detector | Eventos | Detectados | Event Recall | Point Precision | Falsas alarmas / día | Retardo mediano (min) |
|---|---:|---:|---:|---:|---:|---:|
| `static_threshold` | 30 | 17 | 0.567 | 0.181 | 0.580 | 505.0 |
| **`rolling_zscore` (activo)** | **30** | **12** | **0.400** | **0.545** | **0.210** | **505.0** |
| `isolation_forest` | 30 | 14 | 0.467 | 0.361 | 1.125 | 505.0 |

### 6.5 Resumen de drift (`docs/drift_summary.json`)

Comparación `test` (`2,208` filas) vs. `drift_sim` (`2,168` filas), umbral `psi_threshold=0.2`: **`dataset_drift_detected: true`** (`3` de `12` features con drift, `evidently_html_generated: false`).

| Feature | PSI | Media `test` | Media `drift_sim` | Shift relativo | Drift |
|---|---:|---:|---:|---:|---|
| `mnth` | 4.4271 | 7.9891 | 11.0157 | +0.3788 | Sí |
| `temp` | 6.1102 | 0.6956 | 0.3869 | −0.4437 | Sí |
| `atemp` | 6.6554 | 0.6456 | 0.3815 | −0.4092 | Sí |
| `weathersit` | 0.1092 | 1.3370 | 1.5092 | +0.1289 | No |
| `hum` | 0.0633 | 0.6332 | 0.6433 | +0.0160 | No |
| `windspeed` | 0.0374 | 0.1647 | 0.1801 | +0.0937 | No |

### 6.6 Lectura honesta de limitaciones

- **Brecha train/valid:** `boosting` obtiene `train` MAE `14.927` frente a `valid` MAE `35.944`, lo que refleja sobreajuste parcial y un cambio de nivel fuerte entre 2011 y 2012 (demanda media de `148.59` en `train` a `288.35` en `test`).
- **Shift estacional pronunciado:** Al pasar de `test` (verano) a `drift_sim` (otoño/invierno), `temp`, `atemp` y `mnth` muestran PSI > 4.0; sin reentrenamiento periódico, el error se degradará fuera de la distribución observada.
- **Retardo y recall en anomalías:** Aunque `rolling_zscore` minimiza falsas alarmas (`0.210`/día), detecta `12 / 30` eventos (`event_recall=0.400`) con un retardo mediano de `505.0` min en las ventanas amplias de NAB.
- **Dependencia opcional de Evidently:** En el reporte versionado actual, `evidently_html_generated` es `false`; el cálculo PSI nativo siempre está disponible sin dependencias pesadas adicionales.

---

## 7. Evidencia de ejecución y observabilidad

Todas las capturas viven en `docs/capturas/` y son validadas automáticamente por `scripts/check_hygiene.py`.

<details>
<summary>Calidad, pruebas y tracking (Fase 3 y Fase 6)</summary>

| Vista | Captura |
|---|---|
| `make check` (`format`, `lint`, `hygiene` y `pytest`) | ![Phase 6 Make Check](docs/capturas/fase6-make-check.png) |
| Comparativa de corridas en MLflow | ![Phase 3 MLflow Runs](docs/capturas/fase3-mlflow-runs.png) |

</details>

<details>
<summary>Stack local, API y observabilidad (Fase 1, Fase 4 y Fase 5)</summary>

| Vista | Captura |
|---|---|
| Contenedores en Docker Desktop (Fase 1) | ![Phase 1 Docker Desktop](docs/capturas/fase1-docker-desktop.png) |
| Verificación de servicios healthy (Fase 1) | ![Phase 1 Services Healthy](docs/capturas/fase1-servicios-healthy.png) |
| Contenedores en Docker Desktop (`api` + stack, Fase 4) | ![Phase 4 Docker Desktop](docs/capturas/fase4-docker-desktop.png) |
| Interfaz Swagger de FastAPI | ![API Swagger](docs/capturas/fase4-api-swagger.png) |
| Smoke test de salud y predicción | ![Health and Smoke](docs/capturas/fase4-health-smoke.png) |
| Targets en Prometheus (`api` UP, Fase 4) | ![Prometheus Targets](docs/capturas/fase4-prometheus-targets.png) |
| Dashboard API Overview en Grafana | ![Grafana Dashboard](docs/capturas/fase4-grafana-dashboard.png) |
| Targets en Prometheus (`api`, `healer`, `prometheus` UP, Fase 5) | ![Phase 5 Prometheus Targets](docs/capturas/fase5-prometheus-targets.png) |
| Dashboard Self-Healing Controller en Grafana | ![Phase 5 Grafana Healer](docs/capturas/fase5-grafana-healer.png) |

</details>

<details>
<summary>CI/CD e infraestructura Azure (Fase 6)</summary>

| Vista | Captura |
|---|---|
| GitHub Actions CI (`quality` job) | ![Phase 6 GitHub Actions](docs/capturas/fase6-github-actions.png) |
| Azure Resource Group (`rg-selfhealing-dev`) | ![Phase 6 Azure Resources](docs/capturas/fase6-azure-resources.png) |
| Resumen de despliegue en Azure | ![Phase 6 Azure Deployment](docs/capturas/fase6-azure-deployment.png) |

</details>

---

## 8. Requisitos previos y reproducción paso a paso

### Requisitos (WSL / Linux)

- Python `3.12`
- `uv` (gestor de entornos y dependencias)
- Docker con Docker Compose v2
- `make` y `curl`

### Reproducción desde cero

```bash
# 1. Clonar e instalar dependencias (+ crear .env si no existe)
git clone https://github.com/rick-lastra/aiops-mlops-selfhealing.git
cd aiops-mlops-selfhealing
make setup

# 2. Ejecutar pipeline de datos, EDA, entrenamiento, detectores y drift
make data
make eda
make train
make detectors
make drift

# 3. Calidad, higiene y pruebas
make format
make lint
make hygiene
make test
# Equivalente en un solo comando: make check

# 4. Levantar stack completo y verificar en vivo
make up
make health
make predict-smoke
make heal-once
```

Para inspeccionar logs o detener el stack local:

```bash
make ps
make logs
make down
```

---

## 9. Interfaz de uso y contrato de entrada/salida

### Endpoints de la API (`src/selfhealing/serving/app.py`)

| Método | Ruta | Propósito |
|---|---|---|
| `GET` | `/health` | Liveness probe (`{"status": "ok"}`) |
| `GET` | `/ready` | Readiness probe (`200` solo cuando el modelo está cargado; `503` si no) |
| `POST` | `/predict` | Inferencia de demanda horaria (`bike-demand@production`) |
| `POST` | `/admin/reload` | Recarga el alias activo desde MLflow (requiere header `X-Admin-Token` si `ADMIN_TOKEN` está definido) |
| `GET` | `/metrics` | Métricas en formato Prometheus (`text/plain`) |

### Esquema de entrada (`PredictRequest`, `extra="forbid"`)

| Campo | Tipo | Rango válido |
|---|---|---|
| `season` | `int` | `[1, 4]` |
| `yr` | `int` | `[0, 1]` |
| `mnth` | `int` | `[1, 12]` |
| `hr` | `int` | `[0, 23]` |
| `holiday` | `int` | `[0, 1]` |
| `weekday` | `int` | `[0, 6]` |
| `workingday` | `int` | `[0, 1]` |
| `weathersit` | `int` | `[1, 4]` |
| `temp` | `float` | `[0, 1]` |
| `atemp` | `float` | `[0, 1]` |
| `hum` | `float` | `[0, 1]` |
| `windspeed` | `float` | `[0, 1]` |

### Ejemplo de petición y respuesta

Petición (`make predict-smoke`):

```bash
curl -fsS -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"season":1,"yr":1,"mnth":1,"hr":8,"holiday":0,"weekday":3,"workingday":1,"weathersit":1,"temp":0.3,"atemp":0.3,"hum":0.5,"windspeed":0.2}'
```

Esquema de respuesta (`PredictResponse` en `src/selfhealing/serving/schemas.py`):

```json
{
  "prediction": 0.0,
  "model_name": "bike-demand",
  "model_version": "1",
  "model_alias": "production",
  "latency_ms": 0.0
}
```

*(Valores `prediction` y `latency_ms` ilustrativos del esquema; en ejecución real dependen del artefacto cargado desde MLflow y del tiempo de CPU.)*

---

## 10. Despliegue, CI/CD, monitoreo y gobernanza

- **Gobernanza del modelo:** [`docs/model_card.md`](docs/model_card.md) documenta uso previsto, usos fuera de alcance, splits temporales, métricas de `bike-demand@production`, trade-offs de detección y disparadores de reentrenamiento.
- **Decisiones de arquitectura:** actualmente consolidadas en la [Sección 5](#5-decisiones-de-ingeniería-y-trade-offs) de este documento y en los archivos de configuración bajo `configs/` (el repositorio no mantiene aún un directorio separado `docs/ADRs/`).
- **CI (`.github/workflows/ci.yml`):** se ejecuta en cada `push` y `pull_request` a `main`, corriendo `uv sync --frozen`, `make lint`, `make hygiene` y `make test`.
- **CD a Azure (`.github/workflows/cd-azure.yml` + `infra/azure/main.bicep`):**
  - Se activa manualmente (`workflow_dispatch`) o tras un `CI` exitoso en `main` cuando `AZURE_ENABLED=true`.
  - Autenticación sin llaves estáticas vía **OIDC** (`azure/login@v2`) y **User-Assigned Managed Identity** con rol `AcrPull` sobre ACR (`adminUserEnabled: false`).
  - `api`: ingress HTTPS externo en puerto `8000`, probes `/health` y `/ready`, autoescalado `minReplicas: 1` / `maxReplicas: 3`.
  - `healer`: ingress interno en puerto `9100`, réplica única (`minReplicas: 1` / `maxReplicas: 1`) para evitar remediaciones en conflicto.
  - **Control de costos y teardown:** al finalizar pruebas o capturas, el grupo de recursos se elimina con `az group delete --name rg-selfhealing-dev --yes` (ver [`infra/azure/README.md`](infra/azure/README.md)).
- **Monitoreo:** Prometheus raspa `api` (`:8000/metrics`) y `healer` (`:9100/metrics`); Grafana provisiona automáticamente los dashboards de API Overview y Self-Healing Controller; `make drift` monitorea cambio de distribución mediante PSI (`docs/drift_summary.json`).

### Próximos pasos realistas

1. **Formalizar `docs/ADRs/`** con registros cortos de las decisiones clave (split temporal, selección de `rolling_zscore` y guardrails del healer).
2. **Habilitar `Evidently` en un grupo opcional** de dependencias para generar `docs/drift_report.html` reproducible en CI sin inflar la imagen base de serving.
3. **Automatizar alertas y reentrenamiento programado** cuando el PSI en producción supere `>= 0.25` o el MAE en evaluación reciente degrade > 15% frente al gate.

---

## 11. Autor y créditos

- **Autor:** Ricardo Alejandro Lastra Dueñas (`ricardo.lastra@mac.com`)
- **Caso de Uso:** Self-Healing ML Platform — AIOps + MLOps (`aiops-mlops-selfhealing`)
- **Fecha:** 2026-12-28
- **Datos públicos utilizados:** UCI Bike Sharing Dataset y Numenta Anomaly Benchmark (NAB, `realAWSCloudwatch`, commit `ea702d75cc2258d9d7dd35ca8e5e2539d71f3140`).
