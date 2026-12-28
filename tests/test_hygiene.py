import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "check_hygiene", ROOT / "scripts" / "check_hygiene.py"
)
assert SPEC is not None and SPEC.loader is not None
check_hygiene = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check_hygiene)

PNG_SIGNATURE = check_hygiene.PNG_SIGNATURE
check_docker_hygiene = check_hygiene.check_docker_hygiene
check_evidence = check_hygiene.check_evidence
check_secrets = check_hygiene.check_secrets
check_tracked_files = check_hygiene.check_tracked_files
run_all_checks = check_hygiene.run_all_checks


def test_repository_hygiene_passes():
    assert run_all_checks(ROOT) == []


def test_check_tracked_files_flags_env_and_binaries(tmp_path: Path):
    (tmp_path / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (tmp_path / "model.joblib").write_bytes(b"binary")

    issues = check_tracked_files(tmp_path, tracked=[".env", "model.joblib"])

    assert any(".env" in issue for issue in issues)
    assert any("model.joblib" in issue for issue in issues)


def test_check_secrets_flags_real_looking_env_example_and_key(tmp_path: Path):
    (tmp_path / ".env.example").write_text(
        "GRAFANA_ADMIN_PASSWORD=supersecretpassword\n",
        encoding="utf-8",
    )
    fake_aws_key = "AKIA" + "1234567890ABCDEF"
    (tmp_path / "leak.py").write_text(f"token = '{fake_aws_key}'\n", encoding="utf-8")

    issues = check_secrets(tmp_path, tracked=[".env.example", "leak.py"])

    assert any("GRAFANA_ADMIN_PASSWORD" in issue for issue in issues)
    assert any("AWS access key" in issue for issue in issues)


def test_check_docker_hygiene_flags_unpinned_and_public_port(tmp_path: Path):
    (tmp_path / "Dockerfile").write_text("FROM python:latest\n", encoding="utf-8")
    (tmp_path / "docker-compose.yml").write_text(
        """
services:
  web:
    image: nginx
    ports:
      - "0.0.0.0:80:80"
""",
        encoding="utf-8",
    )

    issues = check_docker_hygiene(tmp_path)

    assert any("Dockerfile" in issue for issue in issues)
    assert any("unpinned image" in issue for issue in issues)
    assert any("healthcheck" in issue for issue in issues)
    assert any("non-local port" in issue for issue in issues)


def test_check_evidence_flags_orphan_and_missing_screenshots(tmp_path: Path):
    capturas = tmp_path / "docs" / "capturas"
    capturas.mkdir(parents=True)
    (capturas / "orphan.png").write_bytes(PNG_SIGNATURE + b"data")
    (tmp_path / "README.md").write_text(
        "![Missing](docs/capturas/missing.png)\n",
        encoding="utf-8",
    )

    issues = check_evidence(tmp_path)

    assert any("missing.png" in issue for issue in issues)
    assert any("orphan.png" in issue for issue in issues)
