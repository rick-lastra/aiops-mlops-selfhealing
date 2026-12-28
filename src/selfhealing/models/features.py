"""Demand lags, looked up by timestamp because some hours are missing."""

import pandas as pd

from selfhealing.data.contracts import FEATURES, TARGET

LAGS = {"lag_24h": pd.Timedelta(hours=24), "lag_168h": pd.Timedelta(hours=168)}
LAG_FEATURES = (*FEATURES, *LAGS)


def add_lags(frame: pd.DataFrame) -> pd.DataFrame:
    """Add past demand. A missing source hour stays NaN."""
    history = frame.set_index("timestamp")[TARGET]
    result = frame.copy()
    for name, offset in LAGS.items():
        result[name] = history.reindex(result["timestamp"] - offset).to_numpy()
    return result
