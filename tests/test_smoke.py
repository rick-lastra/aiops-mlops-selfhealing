from pathlib import Path

import yaml

from selfhealing import __version__
from selfhealing.config import Settings

ROOT = Path(__file__).resolve().parents[1]


def load_yaml(relative_path: str) -> dict:
    return yaml.safe_load((ROOT / relative_path).read_text(encoding="utf-8"))


def test_package_version():
    assert __version__ == "0.1.0"


def test_settings_read_environment(monkeypatch):
    monkeypatch.setenv("PROMETHEUS_URL", "http://prometheus:9090")

    assert Settings(_env_file=None).prometheus_url == "http://prometheus:9090"


def test_services_are_pinned_local_only_and_healthchecked():
    services = load_yaml("docker-compose.yml")["services"]

    assert set(services) == {"prometheus", "grafana", "mlflow", "api", "healer"}
    for service in services.values():
        if "image" in service:
            assert ":" in service["image"] and not service["image"].endswith(":latest")
        else:
            assert "build" in service
        assert "healthcheck" in service
        assert all(port.startswith("127.0.0.1:") for port in service["ports"])


def test_scrape_interval_supports_detection_target():
    config = load_yaml("monitoring/prometheus/prometheus.yml")

    assert config["global"]["scrape_interval"] == "5s"
