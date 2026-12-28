"""Download Bike Sharing and NAB, then check them against the data manifest."""

from pathlib import Path

import yaml

from selfhealing.data.download import download_bike, download_nab, verify_manifest

config = yaml.safe_load(Path("configs/data.yaml").read_text(encoding="utf-8"))
bike, nab = config["bike"], config["nab"]

current = {
    "bike/hour.csv": download_bike(bike["url"], Path(bike["raw_path"])),
    "nab_commit": nab["commit"],
    "nab": download_nab(nab["commit"], nab["category"], Path(nab["raw_dir"])),
}
verify_manifest(current, Path(config["manifest_path"]))
print(f"OK: hour.csv and {len(current['nab']) - 1} NAB series")
