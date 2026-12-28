"""Unit tests for the self-healing loop (no network or MLflow required)."""

from __future__ import annotations

import json
from pathlib import Path

from selfhealing.healing.loop import HealerMetrics, SelfHealingAgent
from selfhealing.healing.monitor import HealthSnapshot
from selfhealing.healing.policy import (
    HealingAction,
    HealingDecision,
    RemediationState,
    evaluate_snapshot,
)
from selfhealing.healing.remediator import Remediator

CONFIG = {
    "cooldown_seconds": 60,
    "max_actions_per_hour": 2,
    "min_consecutive_anomalies": 2,
    "history_window": 20,
    "zscore_threshold": 4.0,
    "error_rate_threshold": 0.05,
    "p95_latency_threshold_seconds": 1.0,
    "prediction_mean_min": 0.0,
    "prediction_mean_max": 1000.0,
}


def _snap(
    ts: float,
    api_up: bool = True,
    model_loaded: bool = True,
    version: str | None = "2",
    req_rate: float = 1.0,
    err_rate: float = 0.0,
    p95: float = 0.05,
    pred_mean: float = 180.0,
) -> HealthSnapshot:
    return HealthSnapshot(
        timestamp=ts,
        api_up=api_up,
        model_loaded=model_loaded,
        active_version=version,
        request_rate=req_rate,
        error_rate=err_rate,
        p95_latency_seconds=p95,
        prediction_mean=pred_mean,
    )


def test_healthy_snapshot_records_known_good_version() -> None:
    state = RemediationState()
    decision = evaluate_snapshot(_snap(100.0, version="3"), [], state, CONFIG)

    assert decision.action == HealingAction.NONE
    assert state.last_known_good_version == "3"
    assert state.consecutive_anomalies == 0


def test_api_unreachable_alerts_only() -> None:
    state = RemediationState()
    decision = evaluate_snapshot(_snap(100.0, api_up=False, model_loaded=False), [], state, CONFIG)

    assert decision.action == HealingAction.ALERT_ONLY
    assert decision.reason == "api_unreachable"


def test_model_not_loaded_triggers_reload() -> None:
    state = RemediationState()
    decision = evaluate_snapshot(_snap(100.0, model_loaded=False), [], state, CONFIG)

    assert decision.action == HealingAction.RELOAD_MODEL
    assert decision.reason == "model_not_loaded"


def test_degradation_debounces_then_rolls_back() -> None:
    state = RemediationState(last_known_good_version="1")
    first = evaluate_snapshot(_snap(100.0, version="2", err_rate=0.2), [], state, CONFIG)
    assert first.action == HealingAction.ALERT_ONLY
    assert first.reason.startswith("pending_debounce:")

    second = evaluate_snapshot(_snap(115.0, version="2", err_rate=0.2), [], state, CONFIG)
    assert second.action == HealingAction.ROLLBACK_MODEL
    assert second.target_version == "1"


def test_latency_zscore_anomaly_is_detected() -> None:
    state = RemediationState(last_known_good_version="1")
    history = [_snap(float(i), p95=0.05 + (i % 2) * 0.002) for i in range(15)]

    first = evaluate_snapshot(_snap(100.0, version="2", p95=0.5), history, state, CONFIG)
    assert "latency_zscore_anomaly" in first.reason

    second = evaluate_snapshot(_snap(115.0, version="2", p95=0.5), history, state, CONFIG)
    assert second.action == HealingAction.ROLLBACK_MODEL
    assert "latency_zscore_anomaly" in second.reason


def test_cooldown_and_hourly_cap_guardrails() -> None:
    state = RemediationState()
    state.record_action(100.0)

    cooldown = evaluate_snapshot(_snap(130.0, model_loaded=False), [], state, CONFIG)
    assert cooldown.action == HealingAction.ALERT_ONLY
    assert cooldown.reason == "cooldown_active"

    state.record_action(200.0)
    capped = evaluate_snapshot(_snap(300.0, model_loaded=False), [], state, CONFIG)
    assert capped.action == HealingAction.ALERT_ONLY
    assert capped.reason == "max_actions_reached"


def test_remediator_dry_run_skips_side_effects() -> None:
    calls: list[str] = []
    remediator = Remediator(
        api_url="http://api:8000",
        mlflow_tracking_uri="http://mlflow:5000",
        model_name="bike-demand",
        model_alias="production",
        dry_run=True,
        http_post=lambda url, _h, _t: calls.append(url) or (200, {"model_version": "1"}),
        ready_probe=lambda _u, _t: (True, True, "1"),
    )
    decision = HealingDecision(action=HealingAction.RELOAD_MODEL, reason="model_not_loaded")
    result = remediator.execute(decision)

    assert not result.executed
    assert not result.verified
    assert calls == []


def test_remediator_rollback_switches_alias_reloads_and_verifies() -> None:
    events: list[tuple[str, str]] = []

    def switch_alias(name: str, alias: str, version: str) -> None:
        events.append(("switch", f"{name}@{alias}={version}"))

    def post(url: str, headers: dict[str, str], _timeout: float) -> tuple[int, dict]:
        assert headers["X-Admin-Token"] == "secret"
        events.append(("post", url))
        return 200, {"model_version": "1"}

    remediator = Remediator(
        api_url="http://api:8000",
        mlflow_tracking_uri="http://mlflow:5000",
        model_name="bike-demand",
        model_alias="production",
        admin_token="secret",
        http_post=post,
        ready_probe=lambda _u, _t: (True, True, "1"),
        alias_switcher=switch_alias,
    )
    decision = HealingDecision(
        action=HealingAction.ROLLBACK_MODEL,
        reason="high_error_rate",
        target_version="1",
    )
    result = remediator.execute(decision)

    assert result.executed
    assert result.verified
    assert events == [
        ("switch", "bike-demand@production=1"),
        ("post", "http://api:8000/admin/reload"),
    ]


def test_agent_run_once_logs_audit_event_and_updates_state(tmp_path: Path) -> None:
    audit_path = tmp_path / "healing_events.jsonl"
    metrics = HealerMetrics()
    remediator = Remediator(
        api_url="http://api:8000",
        mlflow_tracking_uri="http://mlflow:5000",
        model_name="bike-demand",
        model_alias="production",
        http_post=lambda _u, _h, _t: (200, {"model_version": "1"}),
        ready_probe=lambda _u, _t: (True, True, "1"),
        version_lister=lambda _n: ["1"],
    )
    agent = SelfHealingAgent(
        collector=lambda: _snap(1000.0, model_loaded=False, version=None),
        remediator=remediator,
        config=CONFIG,
        metrics=metrics,
        audit_log_path=audit_path,
    )

    _snap_out, decision, result = agent.run_once()
    assert decision.action == HealingAction.RELOAD_MODEL
    assert result is not None and result.executed and result.verified
    assert agent.state.last_action_ts == 1000.0

    lines = audit_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["decision"]["action"] == "reload_model"
    assert record["result"]["verified"] is True
