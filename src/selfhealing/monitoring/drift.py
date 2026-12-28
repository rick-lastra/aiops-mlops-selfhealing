"""Data drift monitoring with PSI statistics and optional Evidently reports."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_PSI_THRESHOLD = 0.2
DEFAULT_NUM_BINS = 10


@dataclass(frozen=True)
class FeatureDrift:
    feature: str
    psi: float
    ref_mean: float
    cur_mean: float
    mean_shift_ratio: float
    drifted: bool


def calculate_psi(
    reference: pd.Series,
    current: pd.Series,
    num_bins: int = DEFAULT_NUM_BINS,
) -> float:
    """Compute Population Stability Index (PSI) between reference and current series."""
    ref = pd.to_numeric(reference, errors="coerce").dropna().to_numpy(dtype=float)
    cur = pd.to_numeric(current, errors="coerce").dropna().to_numpy(dtype=float)
    if ref.size == 0 or cur.size == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, num_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if edges.size < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    eps = 1e-6
    ref_pct = np.clip(ref_counts / ref.size, eps, 1.0)
    cur_pct = np.clip(cur_counts / cur.size, eps, 1.0)

    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def compute_drift_summary(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    features: list[str],
    psi_threshold: float = DEFAULT_PSI_THRESHOLD,
) -> dict[str, Any]:
    """Build a structured drift summary across selected features."""
    results: list[FeatureDrift] = []
    for feature in features:
        if feature not in reference.columns or feature not in current.columns:
            continue
        psi = calculate_psi(reference[feature], current[feature])
        ref_mean = float(pd.to_numeric(reference[feature], errors="coerce").mean())
        cur_mean = float(pd.to_numeric(current[feature], errors="coerce").mean())
        denom = abs(ref_mean) if abs(ref_mean) > 1e-9 else 1.0
        mean_shift = (cur_mean - ref_mean) / denom
        results.append(
            FeatureDrift(
                feature=feature,
                psi=round(psi, 4),
                ref_mean=round(ref_mean, 4),
                cur_mean=round(cur_mean, 4),
                mean_shift_ratio=round(mean_shift, 4),
                drifted=psi >= psi_threshold,
            )
        )

    drifted_features = [item.feature for item in results if item.drifted]
    return {
        "reference_rows": int(len(reference)),
        "current_rows": int(len(current)),
        "psi_threshold": psi_threshold,
        "dataset_drift_detected": len(drifted_features) > 0,
        "drifted_features_count": len(drifted_features),
        "total_features": len(results),
        "drifted_features": drifted_features,
        "features": [asdict(item) for item in results],
    }


def generate_evidently_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    features: list[str],
    html_output_path: Path,
) -> bool:
    """Generate an interactive Evidently HTML report if evidently is installed.

    Returns True if the Evidently report was created, False if evidently is unavailable.
    """
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset
    except ImportError:
        try:
            from evidently.metric_preset import DataDriftPreset
            from evidently.report import Report
        except ImportError:
            return False

    cols = [col for col in features if col in reference.columns and col in current.columns]
    report = Report(metrics=[DataDriftPreset()])
    snapshot = report.run(reference_data=reference[cols], current_data=current[cols])
    html_output_path.parent.mkdir(parents=True, exist_ok=True)
    if snapshot is not None and hasattr(snapshot, "save_html"):
        snapshot.save_html(str(html_output_path))
    else:
        report.save_html(str(html_output_path))
    return True
