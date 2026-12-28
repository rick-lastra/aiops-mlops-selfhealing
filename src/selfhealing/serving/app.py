"""FastAPI serving application for bike demand predictions."""

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Response, status
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from selfhealing.config import Settings
from selfhealing.serving.loader import ModelStore, load_from_mlflow
from selfhealing.serving.metrics import ServingMetrics
from selfhealing.serving.schemas import (
    HealthResponse,
    PredictRequest,
    PredictResponse,
    ReadyResponse,
    ReloadResponse,
)

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    store: ModelStore | None = None,
    metrics: ServingMetrics | None = None,
    load_on_startup: bool = True,
) -> FastAPI:
    cfg = settings or Settings()
    model_store = store or ModelStore(
        lambda: load_from_mlflow(cfg.mlflow_tracking_uri, cfg.model_name, cfg.model_alias)
    )
    telemetry = metrics or ServingMetrics()
    telemetry.set_model_loaded(cfg.model_name, cfg.model_alias, None)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if load_on_startup:
            try:
                loaded = model_store.reload()
                telemetry.set_model_loaded(loaded.name, loaded.alias, loaded.version)
                logger.info("Loaded model %s@%s v%s", loaded.name, loaded.alias, loaded.version)
            except Exception:
                telemetry.set_model_loaded(cfg.model_name, cfg.model_alias, None)
                logger.exception("Initial model load failed; /ready will return 503")
        yield

    app = FastAPI(
        title="Self-Healing ML Platform API",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.store = model_store
    app.state.metrics = telemetry
    app.state.settings = cfg

    def verify_admin_token(x_admin_token: str | None = Header(default=None)) -> None:
        if cfg.admin_token and x_admin_token != cfg.admin_token:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid admin token",
            )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        telemetry.requests_total.labels(endpoint="/health", status="200").inc()
        return HealthResponse(status="ok")

    @app.get("/ready", response_model=ReadyResponse)
    def ready() -> ReadyResponse:
        active = model_store.current
        if active is None:
            telemetry.requests_total.labels(endpoint="/ready", status="503").inc()
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model not loaded",
            )
        telemetry.requests_total.labels(endpoint="/ready", status="200").inc()
        return ReadyResponse(
            status="ready",
            model_name=active.name,
            model_alias=active.alias,
            model_version=active.version,
        )

    @app.post("/predict", response_model=PredictResponse)
    def predict(payload: PredictRequest) -> PredictResponse:
        start = time.perf_counter()
        active = model_store.current
        if active is None:
            telemetry.prediction_errors_total.labels(reason="model_not_loaded").inc()
            telemetry.requests_total.labels(endpoint="/predict", status="503").inc()
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model not loaded",
            )
        try:
            value = active.predict_one(payload.to_feature_dict())
        except Exception as exc:
            logger.exception("Prediction failed")
            telemetry.prediction_errors_total.labels(reason="inference_error").inc()
            telemetry.requests_total.labels(endpoint="/predict", status="500").inc()
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Prediction failed",
            ) from exc

        elapsed = time.perf_counter() - start
        telemetry.request_latency_seconds.labels(endpoint="/predict").observe(elapsed)
        telemetry.prediction_value.observe(value)
        telemetry.requests_total.labels(endpoint="/predict", status="200").inc()
        return PredictResponse(
            prediction=value,
            model_name=active.name,
            model_version=active.version,
            model_alias=active.alias,
            latency_ms=round(elapsed * 1000.0, 3),
        )

    @app.post("/admin/reload", response_model=ReloadResponse)
    def reload_model(_: None = Depends(verify_admin_token)) -> ReloadResponse:
        start = time.perf_counter()
        try:
            loaded = model_store.reload()
        except Exception as exc:
            logger.exception("Model reload failed")
            telemetry.requests_total.labels(endpoint="/admin/reload", status="502").inc()
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Failed to reload model from registry",
            ) from exc

        elapsed = time.perf_counter() - start
        telemetry.request_latency_seconds.labels(endpoint="/admin/reload").observe(elapsed)
        telemetry.set_model_loaded(loaded.name, loaded.alias, loaded.version)
        telemetry.requests_total.labels(endpoint="/admin/reload", status="200").inc()
        return ReloadResponse(
            status="reloaded",
            model_name=loaded.name,
            model_alias=loaded.alias,
            model_version=loaded.version,
        )

    @app.get("/metrics")
    def metrics_endpoint() -> Response:
        data = generate_latest(telemetry.registry)
        return Response(content=data, media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
