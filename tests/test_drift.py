from pathlib import Path

import numpy as np
import pandas as pd

from selfhealing.monitoring.drift import (
    calculate_psi,
    compute_drift_summary,
    generate_evidently_report,
)


def test_calculate_psi_near_zero_for_identical_distributions():
    rng = np.random.default_rng(42)
    series = pd.Series(rng.normal(loc=0.5, scale=0.1, size=500))

    assert calculate_psi(series, series) < 0.01


def test_calculate_psi_high_for_shifted_distribution():
    rng = np.random.default_rng(42)
    ref = pd.Series(rng.normal(loc=0.2, scale=0.05, size=500))
    cur = pd.Series(rng.normal(loc=0.8, scale=0.05, size=500))

    assert calculate_psi(ref, cur) > 0.2


def test_compute_drift_summary_identifies_drifted_features():
    rng = np.random.default_rng(7)
    ref = pd.DataFrame(
        {
            "temp": rng.normal(0.7, 0.05, size=400),
            "hum": rng.normal(0.6, 0.05, size=400),
        }
    )
    cur = pd.DataFrame(
        {
            "temp": rng.normal(0.3, 0.05, size=400),
            "hum": rng.normal(0.6, 0.05, size=400),
        }
    )

    summary = compute_drift_summary(ref, cur, features=["temp", "hum"], psi_threshold=0.2)

    assert summary["dataset_drift_detected"] is True
    assert summary["drifted_features"] == ["temp"]
    assert summary["total_features"] == 2
    assert summary["drifted_features_count"] == 1


def test_generate_evidently_report_returns_bool(tmp_path: Path):
    ref = pd.DataFrame({"temp": [0.5, 0.6, 0.7, 0.8]})
    cur = pd.DataFrame({"temp": [0.2, 0.3, 0.4, 0.5]})

    result = generate_evidently_report(ref, cur, ["temp"], tmp_path / "drift.html")

    assert isinstance(result, bool)
    if result:
        assert (tmp_path / "drift.html").is_file()
