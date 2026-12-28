"""Load NAB series and mark the labelled anomaly windows."""

import json
from pathlib import Path

import pandas as pd

from selfhealing.data.contracts import ContractError


def label_points(series: pd.DataFrame, windows: list[list[str]]) -> pd.DataFrame:
    """Return a sorted copy with a boolean is_anomaly column (inclusive windows)."""
    if not {"timestamp", "value"} <= set(series.columns):
        raise ContractError("NAB series need timestamp and value columns")
    if series["value"].isna().any():
        raise ContractError("NAB series contains null values")

    result = series.copy()
    result["timestamp"] = pd.to_datetime(result["timestamp"])
    result = result.sort_values("timestamp", kind="stable").reset_index(drop=True)
    result["is_anomaly"] = False
    for start, end in windows:
        inside = result["timestamp"].between(pd.Timestamp(start), pd.Timestamp(end))
        result.loc[inside, "is_anomaly"] = True
    return result


def load_nab(raw_dir: Path, category: str) -> dict[str, tuple[pd.DataFrame, int]]:
    """Map each series name to (labelled points, number of anomaly windows)."""
    labels = json.loads((raw_dir / "combined_windows.json").read_text(encoding="utf-8"))
    return {
        key: (label_points(pd.read_csv(raw_dir / key), windows), len(windows))
        for key, windows in sorted(labels.items())
        if key.startswith(f"{category}/")
    }
