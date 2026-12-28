"""Thread-safe model store backed by MLflow Model Registry."""

from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock
from typing import Any

import mlflow
import pandas as pd
from mlflow import MlflowClient

from selfhealing.data.contracts import FEATURES


@dataclass(frozen=True)
class LoadedModel:
    model: Any
    name: str
    alias: str
    version: str

    def predict_one(self, features: dict[str, int | float]) -> float:
        frame = pd.DataFrame([{col: features[col] for col in FEATURES}]).astype("float64")
        value = float(self.model.predict(frame)[0])
        return max(0.0, value)


def load_from_mlflow(tracking_uri: str, model_name: str, alias: str) -> LoadedModel:
    """Resolve the registered alias in MLflow and load the corresponding model artifact."""
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    details = client.get_model_version_by_alias(model_name, alias)
    model_uri = f"models:/{model_name}@{alias}"
    model = mlflow.pyfunc.load_model(model_uri)
    return LoadedModel(
        model=model,
        name=model_name,
        alias=alias,
        version=str(details.version),
    )


class ModelStore:
    """Holds the active model and supports atomic reloads without restarting the API."""

    def __init__(self, loader: Callable[[], LoadedModel]) -> None:
        self._loader = loader
        self._lock = Lock()
        self._current: LoadedModel | None = None

    @property
    def current(self) -> LoadedModel | None:
        with self._lock:
            return self._current

    def reload(self) -> LoadedModel:
        loaded = self._loader()
        with self._lock:
            self._current = loaded
        return loaded
