"""CLI entrypoint for the controlled self-healing loop."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path

import yaml
from prometheus_client import start_http_server

from selfhealing.config import Settings
from selfhealing.healing.loop import HealerMetrics, SelfHealingAgent
from selfhealing.healing.monitor import collect_snapshot
from selfhealing.healing.remediator import Remediator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the self-healing controller.")
    parser.add_argument(
        "--config",
        default="configs/healing.yaml",
        help="Path to the healing policy YAML file.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single monitor/decide/remediate cycle and exit.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Evaluate and log decisions without executing remediation actions.",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=None,
        help="Override check interval in seconds.",
    )
    parser.add_argument(
        "--metrics-port",
        type=int,
        default=None,
        help="Port to expose Prometheus metrics (0 disables the server).",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args()
    settings = Settings()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.dry_run:
        config["dry_run"] = True
    if args.interval is not None:
        config["check_interval_seconds"] = args.interval

    metrics = HealerMetrics()
    metrics_port = args.metrics_port
    if metrics_port is None:
        metrics_port = 0 if args.once else settings.healer_metrics_port

    if metrics_port > 0:
        start_http_server(metrics_port, registry=metrics.registry)
        logging.info("Exposing healer Prometheus metrics on :%d/metrics", metrics_port)

    remediator = Remediator(
        api_url=settings.api_url,
        mlflow_tracking_uri=settings.mlflow_tracking_uri,
        model_name=settings.model_name,
        model_alias=settings.model_alias,
        admin_token=settings.admin_token,
        timeout_seconds=float(config.get("request_timeout_seconds", 5.0)),
        verify_timeout_seconds=float(config.get("verify_timeout_seconds", 10.0)),
        dry_run=bool(config.get("dry_run", False)),
    )
    agent = SelfHealingAgent(
        collector=lambda: collect_snapshot(
            api_url=settings.api_url,
            prometheus_url=settings.prometheus_url,
            timeout=float(config.get("request_timeout_seconds", 5.0)),
        ),
        remediator=remediator,
        config=config,
        metrics=metrics,
        audit_log_path=settings.healing_audit_log,
    )

    if args.once:
        snapshot, decision, result = agent.run_once()
        output = {
            "snapshot": asdict(snapshot),
            "decision": {
                "action": decision.action.value,
                "reason": decision.reason,
                "severity": decision.severity,
                "target_version": decision.target_version,
                "details": decision.details,
            },
            "result": asdict(result) if result is not None else None,
        }
        print(json.dumps(output, indent=2))
        return

    logging.info(
        "Starting self-healing loop (api=%s, prometheus=%s, dry_run=%s, interval=%ss)",
        settings.api_url,
        settings.prometheus_url,
        config.get("dry_run", False),
        config.get("check_interval_seconds", 15),
    )
    agent.run_forever()


if __name__ == "__main__":
    main()
