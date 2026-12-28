"""Repository hygiene checks for secrets, artifacts, Docker, and evidence."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MAX_TRACKED_FILE_BYTES = 512 * 1024

REQUIRED_FILES = (
    ".gitignore",
    ".dockerignore",
    ".env.example",
    "uv.lock",
    "README.md",
    "Makefile",
    "Dockerfile",
    "docker-compose.yml",
)

FORBIDDEN_EXTENSIONS = (
    ".joblib",
    ".pkl",
    ".pt",
    ".onnx",
    ".db",
    ".sqlite",
    ".sqlite3",
    ".pem",
    ".key",
)

FORBIDDEN_PATHS = (
    ".env",
    "docs/healing_events.jsonl",
)

SECRET_PATTERNS = (
    ("private key header", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("GitHub token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ("Slack token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
)

TEXT_SCAN_SUFFIXES = (
    ".py",
    ".yml",
    ".yaml",
    ".toml",
    ".json",
    ".md",
    ".sh",
    ".example",
)

PLACEHOLDER_VALUES = {"change-me", "changeme", "example", "placeholder", "your-token-here"}
MARKDOWN_IMAGE_RE = re.compile(r"!\[[^\]]*\]\((docs/capturas/[^)]+)\)")


def list_tracked_files(root: Path = ROOT) -> list[str]:
    output = subprocess.check_output(
        ["git", "ls-files"],
        cwd=root,
        text=True,
    )
    return [line.strip() for line in output.splitlines() if line.strip()]


def check_required_files(root: Path = ROOT) -> list[str]:
    return [f"Missing required file: {rel}" for rel in REQUIRED_FILES if not (root / rel).is_file()]


def check_gitignore(root: Path = ROOT) -> list[str]:
    path = root / ".gitignore"
    if not path.is_file():
        return ["Missing .gitignore"]
    lines = {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    required_entries = (".env", "docs/healing_events.jsonl", "*.joblib", "*.pkl")
    return [
        f".gitignore missing entry: {entry}" for entry in required_entries if entry not in lines
    ]


def check_tracked_files(
    root: Path = ROOT,
    tracked: list[str] | None = None,
) -> list[str]:
    issues: list[str] = []
    files = list_tracked_files(root) if tracked is None else tracked
    for rel in files:
        file_path = root / rel
        if rel in FORBIDDEN_PATHS:
            issues.append(f"Forbidden file tracked in git: {rel}")
        if rel.endswith(FORBIDDEN_EXTENSIONS):
            issues.append(f"Forbidden binary/secret extension tracked in git: {rel}")
        if file_path.is_file() and file_path.stat().st_size > MAX_TRACKED_FILE_BYTES:
            issues.append(
                f"Tracked file exceeds {MAX_TRACKED_FILE_BYTES} bytes: {rel} "
                f"({file_path.stat().st_size} bytes)"
            )
    return issues


def check_secrets(
    root: Path = ROOT,
    tracked: list[str] | None = None,
) -> list[str]:
    issues: list[str] = []
    files = list_tracked_files(root) if tracked is None else tracked
    for rel in files:
        if not rel.endswith(TEXT_SCAN_SUFFIXES) and rel not in {"Makefile", "Dockerfile"}:
            continue
        file_path = root / rel
        if not file_path.is_file():
            continue
        text = file_path.read_text(encoding="utf-8", errors="ignore")
        for label, pattern in SECRET_PATTERNS:
            if pattern.search(text):
                issues.append(f"Potential secret ({label}) in {rel}")
        if rel == ".env.example":
            for line in text.splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#") or "=" not in stripped:
                    continue
                key, value = stripped.split("=", 1)
                if (
                    any(word in key.upper() for word in ("PASSWORD", "TOKEN", "SECRET"))
                    and value.strip().lower() not in PLACEHOLDER_VALUES
                ):
                    issues.append(f".env.example key {key} must use a placeholder value")
    return issues


def check_docker_hygiene(root: Path = ROOT) -> list[str]:
    issues: list[str] = []
    dockerfile = root / "Dockerfile"
    if dockerfile.is_file():
        for lineno, line in enumerate(dockerfile.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = line.strip()
            if not stripped.upper().startswith("FROM "):
                continue
            image = stripped.split()[1]
            if ":" not in image or image.endswith(":latest"):
                issues.append(f"Dockerfile line {lineno} uses unpinned image: {image}")

    compose_path = root / "docker-compose.yml"
    if compose_path.is_file():
        compose = yaml.safe_load(compose_path.read_text(encoding="utf-8")) or {}
        for name, service in (compose.get("services") or {}).items():
            if "image" in service:
                image = str(service["image"])
                if ":" not in image or image.endswith(":latest"):
                    issues.append(f"Compose service '{name}' uses unpinned image: {image}")
            elif "build" not in service:
                issues.append(f"Compose service '{name}' has neither 'image' nor 'build'")
            if "healthcheck" not in service:
                issues.append(f"Compose service '{name}' is missing a healthcheck")
            for port in service.get("ports") or []:
                if not str(port).startswith("127.0.0.1:"):
                    issues.append(f"Compose service '{name}' exposes non-local port: {port}")
    return issues


def check_evidence(root: Path = ROOT) -> list[str]:
    issues: list[str] = []
    readme_path = root / "README.md"
    if not readme_path.is_file():
        return ["Missing README.md"]

    referenced = set(MARKDOWN_IMAGE_RE.findall(readme_path.read_text(encoding="utf-8")))
    for rel in sorted(referenced):
        path = root / rel
        if not path.is_file():
            issues.append(f"README references missing screenshot: {rel}")
            continue
        data = path.read_bytes()
        if len(data) == 0 or not data.startswith(PNG_SIGNATURE):
            issues.append(f"Evidence screenshot is not a valid non-empty PNG: {rel}")

    capturas_dir = root / "docs" / "capturas"
    if capturas_dir.is_dir():
        on_disk = {f"docs/capturas/{p.name}" for p in capturas_dir.glob("*.png")}
        for rel in sorted(on_disk - referenced):
            issues.append(f"Unreferenced screenshot in docs/capturas: {rel}")
    return issues


def run_all_checks(root: Path = ROOT) -> list[str]:
    tracked = list_tracked_files(root)
    issues: list[str] = []
    issues.extend(check_required_files(root))
    issues.extend(check_gitignore(root))
    issues.extend(check_tracked_files(root, tracked))
    issues.extend(check_secrets(root, tracked))
    issues.extend(check_docker_hygiene(root))
    issues.extend(check_evidence(root))
    return issues


def main() -> int:
    issues = run_all_checks(ROOT)
    if issues:
        print("Hygiene check failed:", file=sys.stderr)
        for issue in issues:
            print(f"  - {issue}", file=sys.stderr)
        return 1
    print("Hygiene check passed: no issues found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
