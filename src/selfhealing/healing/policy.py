"""Deterministic self-healing decision policy with safety guardrails."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum

import pandas as pd

from selfhealing.detection.detectors import rolling_zscore
from selfhealing.healing.monitor import HealthSnapshot


class HealingAction(StrEnum):
    NONE = "none"
    RELOAD_MODEL = "reload_model"
    ROLLBACK_MODEL = "rollback_model"
    ALERT_ONLY = "alert_only"


@dataclass(frozen=True)
class HealingDecision:
    action: HealingAction
    reason: str
    severity: str = "info"
    target_version: str | None = None
    details: dict[str, object] = field(default_factory=dict)


@dataclass
class RemediationState:
    """Mutable state tracking cooldowns, hourly action caps, and debounce count."""

    last_action_ts: float | None = None
    action_timestamps: list[float] = field(default_factory=list)
    last_known_good_version: str | None = None
    consecutive_anomalies: int = 0

    def prune(self, now: float, window_seconds: float = 3600.0) -> None:
        cutoff = now - window_seconds
        self.action_timestamps = [ts for ts in self.action_timestamps if ts >= cutoff]

    def actions_in_last_hour(self, now: float) -> int:
        self.prune(now)
        return len(self.action_timestamps)

    def in_cooldown(self, now: float, cooldown_seconds: float) -> bool:
        if self.last_action_ts is None:
            return False
        return (now - self.last_action_ts) < cooldown_seconds

    def record_action(self, ts: float) -> None:
        self.last_action_ts = ts
        self.action_timestamps.append(ts)
        self.consecutive_anomalies = 0


def _detect_zscore_anomaly(
    history: Sequence[float],
    current: float,
    window: int,
    threshold: float,
) -> bool:
    if len(history) < 12:
        return False
    series = pd.Series([*history, current], dtype="float64")
    flags = rolling_zscore(
        series,
        {"window": max(int(window), 12), "zscore_threshold": float(threshold)},
    )
    return bool(flags[-1])


def _apply_guardrails(
    now: float,
    state: RemediationState,
    config: dict,
    intended_action: HealingAction,
    reason: str,
    target_version: str | None = None,
    details: dict[str, object] | None = None,
) -> HealingDecision:
    cooldown_seconds = float(config.get("cooldown_seconds", 60))
    max_per_hour = int(config.get("max_actions_per_hour", 4))
    extra = dict(details or {})

    if state.in_cooldown(now, cooldown_seconds):
        return HealingDecision(
            action=HealingAction.ALERT_ONLY,
            reason="cooldown_active",
            severity="warning",
            target_version=target_version,
            details={**extra, "intended_action": intended_action.value, "trigger": reason},
        )

    if state.actions_in_last_hour(now) >= max_per_hour:
        return HealingDecision(
            action=HealingAction.ALERT_ONLY,
            reason="max_actions_reached",
            severity="critical",
            target_version=target_version,
            details={**extra, "intended_action": intended_action.value, "trigger": reason},
        )

    return HealingDecision(
        action=intended_action,
        reason=reason,
        severity="warning" if intended_action == HealingAction.RELOAD_MODEL else "critical",
        target_version=target_version,
        details=extra,
    )


def evaluate_snapshot(
    snapshot: HealthSnapshot,
    history: Sequence[HealthSnapshot],
    state: RemediationState,
    config: dict,
    available_rollback_version: str | None = None,
) -> HealingDecision:
    """Evaluate a health snapshot and decide whether to take a controlled action."""
    if not snapshot.api_up:
        state.consecutive_anomalies += 1
        return HealingDecision(
            action=HealingAction.ALERT_ONLY,
            reason="api_unreachable",
            severity="critical",
            details={"consecutive_anomalies": state.consecutive_anomalies},
        )

    if not snapshot.model_loaded:
        state.consecutive_anomalies += 1
        return _apply_guardrails(
            now=snapshot.timestamp,
            state=state,
            config=config,
            intended_action=HealingAction.RELOAD_MODEL,
            reason="model_not_loaded",
            target_version=snapshot.active_version,
            details={"consecutive_anomalies": state.consecutive_anomalies},
        )

    reasons: list[str] = []
    error_threshold = float(config.get("error_rate_threshold", 0.05))
    latency_threshold = float(config.get("p95_latency_threshold_seconds", 1.0))
    pred_min = float(config.get("prediction_mean_min", 0.0))
    pred_max = float(config.get("prediction_mean_max", 1000.0))
    history_window = int(config.get("history_window", 30))
    zscore_threshold = float(config.get("zscore_threshold", 4.0))
    min_consecutive = int(config.get("min_consecutive_anomalies", 2))

    if snapshot.request_rate > 0 and snapshot.error_rate > error_threshold:
        reasons.append("high_error_rate")

    if snapshot.p95_latency_seconds > latency_threshold:
        reasons.append("high_latency")

    if snapshot.request_rate > 0 and not (pred_min <= snapshot.prediction_mean <= pred_max):
        reasons.append("prediction_out_of_range")

    latency_history = [item.p95_latency_seconds for item in history if item.request_rate > 0]
    pred_history = [item.prediction_mean for item in history if item.request_rate > 0]

    if snapshot.request_rate > 0 and _detect_zscore_anomaly(
        latency_history, snapshot.p95_latency_seconds, history_window, zscore_threshold
    ):
        reasons.append("latency_zscore_anomaly")

    if snapshot.request_rate > 0 and _detect_zscore_anomaly(
        pred_history, snapshot.prediction_mean, history_window, zscore_threshold
    ):
        reasons.append("prediction_zscore_anomaly")

    if not reasons:
        state.consecutive_anomalies = 0
        if snapshot.active_version is not None:
            state.last_known_good_version = snapshot.active_version
        return HealingDecision(action=HealingAction.NONE, reason="healthy", severity="info")

    state.consecutive_anomalies += 1
    primary_reason = ",".join(reasons)
    details: dict[str, object] = {
        "reasons": reasons,
        "consecutive_anomalies": state.consecutive_anomalies,
        "active_version": snapshot.active_version,
        "error_rate": snapshot.error_rate,
        "p95_latency_seconds": snapshot.p95_latency_seconds,
        "prediction_mean": snapshot.prediction_mean,
    }

    if state.consecutive_anomalies < min_consecutive:
        return HealingDecision(
            action=HealingAction.ALERT_ONLY,
            reason=f"pending_debounce:{primary_reason}",
            severity="warning",
            details=details,
        )

    rollback_target = available_rollback_version or state.last_known_good_version
    if rollback_target and rollback_target != snapshot.active_version:
        return _apply_guardrails(
            now=snapshot.timestamp,
            state=state,
            config=config,
            intended_action=HealingAction.ROLLBACK_MODEL,
            reason=primary_reason,
            target_version=rollback_target,
            details=details,
        )

    return _apply_guardrails(
        now=snapshot.timestamp,
        state=state,
        config=config,
        intended_action=HealingAction.RELOAD_MODEL,
        reason=primary_reason,
        target_version=snapshot.active_version,
        details=details,
    )
