import pandas as pd
import pytest

from selfhealing.data.contracts import FEATURES, ContractError, assert_no_leakage, validate_bike
from selfhealing.data.download import verify_manifest
from selfhealing.data.nab import label_points
from selfhealing.data.split import temporal_split

SPLIT = {"train_end": "2012-01-02", "valid_end": "2012-01-03", "test_end": "2012-01-04"}


def make_bike(days: int = 5) -> pd.DataFrame:
    stamps = pd.date_range("2012-01-01", periods=days * 24, freq="h")
    frame = pd.DataFrame(
        {
            "instant": range(1, len(stamps) + 1),
            "dteday": stamps.strftime("%Y-%m-%d"),
            "hr": stamps.hour,
            "mnth": stamps.month,
            "weekday": (stamps.day_of_week + 1) % 7,
            "casual": 2,
            "registered": 8,
            "cnt": 10,
        }
    )
    constants = {"season": 1, "yr": 1, "holiday": 0, "workingday": 1, "weathersit": 1}
    weather = {"temp": 0.5, "atemp": 0.5, "hum": 0.6, "windspeed": 0.2}
    return frame.assign(**constants, **weather)


def test_valid_frame_is_sorted_by_time():
    result = validate_bike(make_bike().sample(frac=1, random_state=7))

    assert result["timestamp"].is_monotonic_increasing


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [("hr", 24, "hr outside"), ("temp", None, "Null"), ("cnt", 11, "does not match")],
)
def test_contract_rejects_bad_values(column, value, message):
    frame = make_bike()
    frame[column] = frame[column].astype(float)
    frame.loc[0, column] = value

    with pytest.raises(ContractError, match=message):
        validate_bike(frame)


def test_contract_rejects_duplicated_hours():
    frame = make_bike()

    with pytest.raises(ContractError, match="Duplicated"):
        validate_bike(pd.concat([frame, frame.head(1)]))


def test_features_do_not_leak_the_target():
    assert_no_leakage(FEATURES)
    with pytest.raises(ContractError, match="leakage"):
        assert_no_leakage([*FEATURES, "registered"])


def test_split_is_ordered_and_complete():
    frame = validate_bike(make_bike())
    blocks = list(temporal_split(frame, **SPLIT).values())

    assert sum(len(block) for block in blocks) == len(frame)
    for earlier, later in zip(blocks[:-1], blocks[1:], strict=True):
        assert earlier["timestamp"].max() < later["timestamp"].min()


def test_split_rejects_unordered_dates():
    with pytest.raises(ContractError, match="increasing"):
        temporal_split(validate_bike(make_bike()), "2012-01-03", "2012-01-02", "2012-01-04")


def test_anomaly_windows_are_inclusive():
    stamps = pd.date_range("2014-01-01", periods=5, freq="5min").astype(str)
    series = pd.DataFrame({"timestamp": stamps, "value": range(5)})

    result = label_points(series, [[stamps[1], stamps[3]]])

    assert result["is_anomaly"].tolist() == [False, True, True, True, False]


def test_manifest_detects_changed_data(tmp_path):
    path = tmp_path / "manifest.json"
    verify_manifest({"file": "aaa"}, path)
    verify_manifest({"file": "aaa"}, path)

    with pytest.raises(ValueError, match="differs"):
        verify_manifest({"file": "bbb"}, path)
