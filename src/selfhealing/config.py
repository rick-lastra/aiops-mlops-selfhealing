"""Runtime settings, read from environment variables or a local .env file."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    prometheus_url: str = "http://localhost:9090"
    mlflow_tracking_uri: str = "http://localhost:5000"
    api_url: str = "http://localhost:8000"
    model_name: str = "bike-demand"
    model_alias: str = "production"
    model_metadata_path: str = "models/model_metadata.json"
    admin_token: str | None = None
    healer_metrics_port: int = 9100
    healing_audit_log: str = "docs/healing_events.jsonl"
