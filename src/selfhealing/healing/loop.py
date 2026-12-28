"""Self-healing control loop, Prometheus metrics, and JSONL audit log."""

from __future__ import annotations

import json
import logging
import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from threading import Event

from prometheus_client import CollectorRegistry, Counter, Gauge

from selfhealing.healing.monitor import HealthSnapshot
from selfhealing.healing.policy import (
    HealingAction,
    HealingDecision,
    RemediationState,
    evaluate_snapshot,
)
from selfhealing.healing.remediator import RemediationResult, Remediator

logger = logging.getLogger(__name__)


class HealerMetrics:
    """Prometheus telemetry exposed by the self-healing controller."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()
        self.checks_total = Counter(
            "healer_checks_total",
            "Total health evaluation cycles performed.",
            ["outcome"],
            registry=self.registry,
        )
        self.actions_total = Counter(
            "healer_actions_total",
            "Total remediation actions executed.",
            ["action", "verified"],
            registry=self.registry,
        )
        self.anomalies_total = Counter(
            "healer_anomalies_total",
            "Total anomaly decisions triggered by reason.",
            ["reason"],
            registry=self.registry,
        )
        self.api_up = Gauge(
            "healer_api_up",
            "Whether the serving API /health probe succeeded (1 or 0).",
            registry=self.registry,
        )
        self.model_loaded = Gauge(
            "healer_model_loaded",
            "Whether the serving API /ready probe reported a loaded model (1 or 0).",
            registry=self.registry,
        )
        self.cooldown_active = Gauge(
            "healer_cooldown_active",
            "Whether remediation cooldown is currently active (1 or 0).",
            registry=self.registry,
        )
        self.last_action_timestamp_seconds = Gauge(
            "healer_last_action_timestamp_seconds",
            "Unix timestamp of the last executed remediation action.",
            registry=self.registry,
        )


def append_audit_event(path: Path, event: dict[str, object]) -> None:
    """Append a structured JSON line to the audit log."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, sort_keys=True) + "\n")


class SelfHealingAgent:
    """Runs monitor -> evaluate -> remediate -> verify cycles with audit logging."""

    def __init__(
        self,
        collector: Callable[[], HealthSnapshot],
        remediator: Remediator,
        config: dict,
        metrics: HealerMetrics | None = None,
        audit_log_path: str | Path | None = None,
    ) -> None:
        self.collector = collector
        self.remediator = remediator
        self.config = config
        self.metrics = metrics or HealerMetrics()
        self.audit_log_path = Path(audit_log_path) if audit_log_path else None
        self.state = RemediationState()
        self.history: deque[HealthSnapshot] = deque(maxlen=int(config.get("history_window", 30)))

    def run_once(self) -> tuple[HealthSnapshot, HealingDecision, RemediationResult | None]:
        snapshot = self.collector()
        rollback_version = self.state.last_known_good_version
        if not rollback_version or rollback_version == snapshot.active_version:
            found = self.remediator.find_rollback_version(snapshot.active_version)
            if found:
                rollback_version = found

        decision = evaluate_snapshot(
            snapshot=snapshot,
            history=list(self.history),
            state=self.state,
            config=self.config,
            available_rollback_version=rollback_version,
        )
        self.history.append(snapshot)

        self.metrics.api_up.set(1.0 if snapshot.api_up else 0.0)
        self.metrics.model_loaded.set(1.0 if snapshot.model_loaded else 0.0)
        cooldown_seconds = float(self.config.get("cooldown_seconds", 60))
        self.metrics.cooldown_active.set(
            1.0 if self.state.in_cooldown(snapshot.timestamp, cooldown_seconds) else 0.0
        )
        self.metrics.checks_total.labels(outcome=decision.action.value).inc()

        result: RemediationResult | None = None
        if decision.action != HealingAction.NONE:
            self.metrics.anomalies_total.labels(reason=decision.reason).inc()
            result = self.remediator.execute(decision)
            if result.executed:
                self.state.record_action(snapshot.timestamp)
                self.metrics.last_action_timestamp_seconds.set(snapshot.timestamp)
                self.metrics.actions_total.labels(
                    action=result.action.value,
                    verified=str(result.verified).lower(),
                ).inc()
                self.metrics.cooldown_active.set(1.0)

            event = {
                "timestamp_utc": datetime.fromtimestamp(snapshot.timestamp, tz=UTC).isoformat(),
                "snapshot": asdict(snapshot),
                "decision": {
                    "action": decision.action.value,
                    "reason": decision.reason,
                    "severity": decision.severity,
                    "target_version": decision.target_version,
                    "details": decision.details,
                },
                "result": {
                    "executed": result.executed,
                    "verified": result.verified,
                    "target_version": result.target_version,
                    "message": result.message,
                },
            }
            if self.audit_log_path is not None:
                append_audit_event(self.audit_log_path, event)
            logger.warning("Healing event: %s", json.dumps(event))

        return snapshot, decision, result

    def run_forever(self, stop_event: Event | None = None) -> None:
        interval = float(self.config.get("check_interval_seconds", 15))
        while stop_event is None or not stop_event.is_set():
            try:
                self.run_once()
            except Exception:
                logger.exception("Self-healing check failed unexpectedly")
            if stop_event is not None:
                stop_event.wait(interval)
            else:
                time.sleep(interval)
