"""Deterministic exploration summary, written to docs/eda_summary.json."""

import json
from pathlib import Path

import pandas as pd
import yaml

from selfhealing.data.contracts import FEATURES, TARGET, assert_no_leakage, validate_bike
from selfhealing.data.nab import load_nab
from selfhealing.data.split import temporal_split

config = yaml.safe_load(Path("configs/data.yaml").read_text(encoding="utf-8"))

frame = validate_bike(pd.read_csv(config["bike"]["raw_path"]))
assert_no_leakage(FEATURES)
blocks = temporal_split(frame, **config["bike"]["split"])

stamps = frame["timestamp"]
expected_hours = int((stamps.max() - stamps.min()) / pd.Timedelta(hours=1)) + 1
series = load_nab(Path(config["nab"]["raw_dir"]), config["nab"]["category"])

summary = {
    "bike": {
        "rows": len(frame),
        "start": str(stamps.min()),
        "end": str(stamps.max()),
        "missing_hours": expected_hours - len(frame),
        "blocks": {
            name: {
                "rows": len(block),
                "mean_demand": round(float(block[TARGET].mean()), 2),
                "median_demand": float(block[TARGET].median()),
                "mean_temp": round(float(block["temp"].mean()), 3),
                "mean_humidity": round(float(block["hum"].mean()), 3),
            }
            for name, block in blocks.items()
        },
    },
    "nab": {
        "series": len(series),
        "points": sum(len(points) for points, _ in series.values()),
        "anomaly_points": int(sum(points["is_anomaly"].sum() for points, _ in series.values())),
        "anomaly_windows": sum(windows for _, windows in series.values()),
    },
}

text = json.dumps(summary, indent=2)
Path("docs/eda_summary.json").write_text(text + "\n", encoding="utf-8")
print(text)
