"""Unit tests for the FastAPI serving layer (no network or MLflow required)."""

from fastapi.testclient import TestClient

from selfhealing.config import Settings
from selfhealing.serving.app import create_app
from selfhealing.serving.loader import LoadedModel, ModelStore
from selfhealing.serving.metrics import ServingMetrics

VALID_PAYLOAD = {
    "season": 1,
    "yr": 1,
    "mnth": 1,
    "hr": 8,
    "holiday": 0,
    "weekday": 3,
    "workingday": 1,
    "weathersit": 1,
    "temp": 0.3,
    "atemp": 0.3,
    "hum": 0.5,
    "windspeed": 0.2,
}


class StubModel:
    def __init__(self, value: float) -> None:
        self.value = value

    def predict(self, frame):
        return [self.value for _ in range(len(frame))]


def _make_store(version: str = "1", value: float = 142.5) -> tuple[ModelStore, dict]:
    state: dict = {"version": version, "value": value}

    def loader() -> LoadedModel:
        return LoadedModel(
            model=StubModel(state["value"]),
            name="bike-demand",
            alias="production",
            version=state["version"],
        )

    return ModelStore(loader), state


def test_health_and_ready_without_model() -> None:
    store, _ = _make_store()
    app = create_app(
        settings=Settings(),
        store=store,
        metrics=ServingMetrics(),
        load_on_startup=False,
    )
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        assert client.post("/predict", json=VALID_PAYLOAD).status_code == 503


def test_predict_validation_and_non_negative_clamp() -> None:
    store, _ = _make_store(version="2", value=-15.0)
    app = create_app(
        settings=Settings(),
        store=store,
        metrics=ServingMetrics(),
        load_on_startup=True,
    )
    with TestClient(app) as client:
        bad = dict(VALID_PAYLOAD, hr=99)
        assert client.post("/predict", json=bad).status_code == 422

        response = client.post("/predict", json=VALID_PAYLOAD)
        assert response.status_code == 200
        body = response.json()
        assert body["prediction"] == 0.0
        assert body["model_version"] == "2"
        assert body["model_alias"] == "production"


def test_metrics_and_admin_reload() -> None:
    store, state = _make_store(version="1", value=200.0)
    app = create_app(
        settings=Settings(admin_token="secret"),
        store=store,
        metrics=ServingMetrics(),
        load_on_startup=True,
    )
    with TestClient(app) as client:
        assert client.get("/ready").json()["model_version"] == "1"
        assert client.post("/predict", json=VALID_PAYLOAD).status_code == 200

        assert client.post("/admin/reload").status_code == 401
        state["version"] = "3"
        state["value"] = 310.0

        reloaded = client.post("/admin/reload", headers={"X-Admin-Token": "secret"})
        assert reloaded.status_code == 200
        assert reloaded.json()["model_version"] == "3"

        metrics_text = client.get("/metrics").text
        assert "api_requests_total" in metrics_text
        assert "api_request_latency_seconds" in metrics_text
        assert "api_model_loaded" in metrics_text
        assert 'model_version="3"' in metrics_text
