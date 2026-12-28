"""Reproducible downloads with SHA-256 tracking."""

import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path


def fetch(url: str, timeout: int = 60) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "selfhealing/0.1"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def save(content: bytes, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def download_bike(url: str, destination: Path) -> str:
    """Extract only hour.csv from the UCI archive and return its hash."""
    with zipfile.ZipFile(io.BytesIO(fetch(url))) as archive:
        content = archive.read("hour.csv")
    save(content, destination)
    return sha256(content)


def download_nab(commit: str, category: str, destination: Path) -> dict[str, str]:
    """Download the labels file and every series of one NAB category."""
    base = f"https://raw.githubusercontent.com/numenta/NAB/{commit}"
    labels_content = fetch(f"{base}/labels/combined_windows.json")
    labels = json.loads(labels_content)
    series = sorted(key for key in labels if key.startswith(f"{category}/"))
    if not series:
        raise ValueError(f"No NAB series found for category {category!r}")

    save(labels_content, destination / "combined_windows.json")
    hashes = {"combined_windows.json": sha256(labels_content)}
    for key in series:
        content = fetch(f"{base}/data/{key}")
        save(content, destination / key)
        hashes[key] = sha256(content)
    return hashes


def verify_manifest(current: dict, manifest_path: Path) -> None:
    """Write the manifest on the first run; fail later if any file changed."""
    if manifest_path.exists():
        expected = json.loads(manifest_path.read_text(encoding="utf-8"))
        if expected != current:
            raise ValueError(f"Downloaded data differs from {manifest_path}")
        return
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n", encoding="utf-8")
