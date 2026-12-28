from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from selfhealing.detection.detectors import DETECTORS, debounce
from selfhealing.detection.evaluate import evaluate_series

CONFIG = yaml.safe_load(Path("configs/detector.yaml").read_text(encoding="utf-8"))


def make_series(length: int = 600) -> pd.Series:
    values = np.random.default_rng(0).normal(50, 1, length)
    values[400:410] = 90
    return pd.Series(values)


# Isolation Forest is left out on purpose: with a short calibration it can score an
# unseen extreme value below normal calibration points (see the NAB benchmark).
@pytest.mark.parametrize("name", ["static_threshold", "rolling_zscore"])
def test_detectors_find_a_clear_spike(name):
    assert DETECTORS[name](make_series(), CONFIG)[400:410].any()


@pytest.mark.parametrize("name", DETECTORS)
def test_detectors_are_causal(name):
    series = make_series()
    full = DETECTORS[name](series, CONFIG)[:450]

    np.testing.assert_array_equal(
        DETECTORS[name](
            series.iloc[:450],
            {**CONFIG, "calibration_fraction": CONFIG["calibration_fraction"] * 600 / 450},
        ),
        full,
    )


def test_debounce_needs_consecutive_points():
    flags = np.array([True, False, True, True, True])

    assert debounce(flags, 2).tolist() == [False, False, False, True, True]


def test_event_metrics():
    points = pd.DataFrame(
        {
            "timestamp": pd.date_range("2014-01-01", periods=10, freq="5min"),
            "is_anomaly": [False, False, True, True, True, False, False, False, False, False],
        }
    )
    alerts = np.array([False, False, False, True, False, False, False, True, True, False])

    result = evaluate_series(points, alerts, start=0)

    assert (result["events"], result["detected"], result["false_alarms"]) == (1, 1, 1)
    assert result["delays"] == [5.0]
