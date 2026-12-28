"""Three causal detectors: each alert uses only current and past values."""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

FLOOR = 1e-9


def calibration_size(length: int, fraction: float) -> int:
    return max(int(length * fraction), 2)


def debounce(flags: np.ndarray, minimum: int) -> np.ndarray:
    """Alert only after `minimum` consecutive flagged points."""
    series = pd.Series(flags.astype(int))
    return (series.rolling(minimum, min_periods=minimum).sum() == minimum).to_numpy()


def static_threshold(values: pd.Series, config: dict) -> np.ndarray:
    head = values.iloc[: calibration_size(len(values), config["calibration_fraction"])]
    spread = max(float(head.std()), FLOOR)
    return ((values - head.mean()).abs() > config["static_k"] * spread).to_numpy()


def rolling_zscore(values: pd.Series, config: dict) -> np.ndarray:
    past = values.shift(1).rolling(config["window"], min_periods=12)
    spread = past.std().clip(lower=FLOOR)
    return (((values - past.mean()) / spread).abs() > config["zscore_threshold"]).to_numpy()


def isolation_forest(values: pd.Series, config: dict) -> np.ndarray:
    past = values.shift(1).rolling(config["window"], min_periods=1)
    table = pd.DataFrame(
        {
            "value": values,
            "step": values.diff(),
            "deviation": values - past.mean(),
            "spread": past.std(),
        }
    ).fillna(0.0)
    head = table.iloc[: calibration_size(len(values), config["calibration_fraction"])]
    model = IsolationForest(n_estimators=100, random_state=config["seed"]).fit(head)
    limit = np.quantile(-model.score_samples(head), config["forest_quantile"])
    return -model.score_samples(table) > limit


DETECTORS = {
    "static_threshold": static_threshold,
    "rolling_zscore": rolling_zscore,
    "isolation_forest": isolation_forest,
}
