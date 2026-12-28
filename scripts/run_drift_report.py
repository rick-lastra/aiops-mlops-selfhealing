"""Generate a data drift summary (and Evidently HTML report when installed)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from selfhealing.data.contracts import FEATURES, validate_bike
from selfhealing.data.split import temporal_split
from selfhealing.monitoring.drift import (
    DEFAULT_PSI_THRESHOLD,
    compute_drift_summary,
    generate_evidently_report,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run data drift report against drift_sim.")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--bike-csv", default="data/raw/bike/hour.csv")
    parser.add_argument("--reference-block", default="test")
    parser.add_argument("--current-block", default="drift_sim")
    parser.add_argument("--psi-threshold", type=float, default=DEFAULT_PSI_THRESHOLD)
    parser.add_argument("--summary-out", default="docs/drift_summary.json")
    parser.add_argument("--html-out", default="docs/drift_report.html")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(Path(args.data_config).read_text(encoding="utf-8"))
    bike_cfg = cfg["bike"]
    split_cfg = bike_cfg["split"]

    frame = validate_bike(pd.read_csv(Path(args.bike_csv)))
    blocks = temporal_split(
        frame,
        train_end=split_cfg["train_end"],
        valid_end=split_cfg["valid_end"],
        test_end=split_cfg["test_end"],
    )
    reference = blocks[args.reference_block]
    current = blocks[args.current_block]

    features = list(FEATURES)
    summary = compute_drift_summary(
        reference=reference,
        current=current,
        features=features,
        psi_threshold=args.psi_threshold,
    )
    summary["reference_block"] = args.reference_block
    summary["current_block"] = args.current_block

    evidently_generated = generate_evidently_report(
        reference=reference,
        current=current,
        features=features,
        html_output_path=Path(args.html_out),
    )
    summary["evidently_html_generated"] = evidently_generated

    summary_path = Path(args.summary_out)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"Drift summary written to {summary_path} "
        f"(drifted={summary['drifted_features_count']}/{summary['total_features']}, "
        f"evidently_html={evidently_generated})"
    )


if __name__ == "__main__":
    main()
