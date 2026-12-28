"""Data contract for the UCI Bike Sharing hourly file."""

import pandas as pd

TARGET = "cnt"

# casual + registered == cnt, so both reveal the target.
LEAKAGE_COLUMNS = frozenset({"casual", "registered", "cnt"})

FEATURES = (
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
)

RANGES = {
    "season": (1, 4),
    "yr": (0, 1),
    "mnth": (1, 12),
    "hr": (0, 23),
    "holiday": (0, 1),
    "weekday": (0, 6),
    "workingday": (0, 1),
    "weathersit": (1, 4),
    "temp": (0, 1),
    "atemp": (0, 1),
    "hum": (0, 1),
    "windspeed": (0, 1),
}

REQUIRED = ("instant", "dteday", *FEATURES, "casual", "registered", TARGET)


class ContractError(ValueError):
    """The data does not meet the contract."""


def validate_bike(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate the raw frame and return a time-sorted copy with a timestamp column."""
    missing = sorted(set(REQUIRED) - set(frame.columns))
    if missing:
        raise ContractError(f"Missing columns: {missing}")
    if frame.empty:
        raise ContractError("The dataset is empty")

    nulls = frame[list(REQUIRED)].isna().sum()
    if nulls.any():
        raise ContractError(f"Null values: {nulls[nulls > 0].to_dict()}")

    for column, (low, high) in RANGES.items():
        if not frame[column].between(low, high).all():
            raise ContractError(f"{column} outside [{low}, {high}]")

    if (frame[["casual", "registered", TARGET]] < 0).any().any():
        raise ContractError("Negative rental counts")
    if not (frame["casual"] + frame["registered"] == frame[TARGET]).all():
        raise ContractError("casual + registered does not match cnt")

    result = frame.copy()
    result["timestamp"] = pd.to_datetime(result["dteday"]) + pd.to_timedelta(result["hr"], unit="h")
    if result["timestamp"].duplicated().any():
        raise ContractError("Duplicated hours")
    return result.sort_values("timestamp").reset_index(drop=True)


def assert_no_leakage(columns) -> None:
    """Fail if any model input reveals the target."""
    forbidden = sorted(LEAKAGE_COLUMNS & set(columns))
    if forbidden:
        raise ContractError(f"Target leakage through: {forbidden}")
