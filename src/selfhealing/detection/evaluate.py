"""Event-level metrics, counted only after the calibration period."""

import pandas as pd

from selfhealing.detection.detectors import DETECTORS, calibration_size, debounce


def runs(mask: pd.Series) -> list[pd.Index]:
    """Index of every contiguous run of True values."""
    groups = (mask != mask.shift()).cumsum()
    return [chunk.index for _, chunk in mask[mask].groupby(groups[mask])]


def evaluate_series(points: pd.DataFrame, alerts, start: int) -> dict:
    frame = points.assign(alert=alerts).iloc[start:]
    delays, events = [], 0
    for window in runs(frame["is_anomaly"]):
        events += 1
        inside = frame.loc[window]
        if inside["alert"].any():
            first = inside.loc[inside["alert"], "timestamp"].iloc[0]
            delays.append((first - inside["timestamp"].iloc[0]).total_seconds() / 60)
    false_alarms = sum(not frame.loc[run, "is_anomaly"].any() for run in runs(frame["alert"]))
    days = (frame["timestamp"].iloc[-1] - frame["timestamp"].iloc[0]).total_seconds() / 86400
    return {
        "events": events,
        "detected": len(delays),
        "delays": delays,
        "false_alarms": int(false_alarms),
        "days": days,
        "alert_points": int(frame["alert"].sum()),
        "true_alert_points": int((frame["alert"] & frame["is_anomaly"]).sum()),
    }


def benchmark(series: dict, config: dict) -> dict:
    report = {}
    for name, detector in DETECTORS.items():
        rows = []
        for points, _ in series.values():
            alerts = debounce(detector(points["value"], config), config["min_consecutive"])
            start = calibration_size(len(points), config["calibration_fraction"])
            rows.append(evaluate_series(points, alerts, start))
        events = sum(row["events"] for row in rows)
        detected = sum(row["detected"] for row in rows)
        alert_points = sum(row["alert_points"] for row in rows)
        delays = [delay for row in rows for delay in row["delays"]]
        report[name] = {
            "events": events,
            "detected": detected,
            "event_recall": round(detected / events, 3) if events else None,
            "point_precision": round(
                sum(row["true_alert_points"] for row in rows) / alert_points, 3
            )
            if alert_points
            else None,
            "false_alarms_per_day": round(
                sum(row["false_alarms"] for row in rows) / sum(row["days"] for row in rows), 3
            ),
            "median_delay_minutes": float(pd.Series(delays).median()) if delays else None,
        }
    return report
