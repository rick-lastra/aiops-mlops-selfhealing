"""Benchmark the three detectors on NAB and write docs/detector_benchmark.json."""

import json
from pathlib import Path

import yaml

from selfhealing.data.nab import load_nab
from selfhealing.detection.evaluate import benchmark

nab = yaml.safe_load(Path("configs/data.yaml").read_text(encoding="utf-8"))["nab"]
config = yaml.safe_load(Path("configs/detector.yaml").read_text(encoding="utf-8"))

report = benchmark(load_nab(Path(nab["raw_dir"]), nab["category"]), config)
Path("docs/detector_benchmark.json").write_text(
    json.dumps({"config": config, "results": report}, indent=2) + "\n", encoding="utf-8"
)
print(json.dumps(report, indent=2))
