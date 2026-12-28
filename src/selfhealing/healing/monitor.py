"""Telemetry collection from the serving API and Prometheus."""

from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass


@dataclass(frozen=True)
class HealthSnapshot:
    """Point-in-time view of the serving API health and model telemetry."""

    timestamp: float
    api_up: bool
    model_loaded: bool
    active_version: str | None = None
    request_rate: float = 0.0
    error_rate: float = 0.0
    p95_latency_seconds: float = 0.0
    prediction_mean: float = 0.0


def _http_get_json(url: str, timeout: float) -> tuple[int, dict]:
    request = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
            return int(response.status), json.loads(body) if body else {}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")
        try:
            payload = json.loads(body) if body else {}
        except json.JSONDecodeError:
            payload = {}
        return int(exc.code), payload


def query_prometheus_scalar(prometheus_url: str, promql: str, timeout: float = 5.0) -> float:
    """Run an instant PromQL query and return a finite float (0.0 if empty/NaN)."""
    query = urllib.parse.urlencode({"query": promql})
    url = f"{prometheus_url.rstrip('/')}/api/v1/query?{query}"
    try:
        status, payload = _http_get_json(url, timeout=timeout)
    except (OSError, ValueError, urllib.error.URLError):
        return 0.0

    if status != 200 or payload.get("status") != "success":
        return 0.0

    results = payload.get("data", {}).get("result", [])
    if not results:
        return 0.0

    try:
        value = float(results[0]["value"][1])
    except (KeyError, IndexError, TypeError, ValueError):
        return 0.0
    return value if math.isfinite(value) else 0.0


def probe_api(api_url: str, timeout: float = 5.0) -> tuple[bool, bool, str | None]:
    """Check /health and /ready endpoints. Returns (api_up, model_loaded, active_version)."""
    base = api_url.rstrip("/")
    try:
        health_status, _ = _http_get_json(f"{base}/health", timeout=timeout)
    except (OSError, ValueError, urllib.error.URLError):
        return False, False, None

    if health_status != 200:
        return False, False, None

    try:
        ready_status, ready_payload = _http_get_json(f"{base}/ready", timeout=timeout)
    except (OSError, ValueError, urllib.error.URLError):
        return True, False, None

    if ready_status == 200:
        version = ready_payload.get("model_version")
        return True, True, str(version) if version is not None else None
    return True, False, None


def collect_snapshot(
    api_url: str,
    prometheus_url: str,
    timeout: float = 5.0,
    now: float | None = None,
) -> HealthSnapshot:
    """Collect a combined health snapshot from API probes and Prometheus."""
    ts = time.time() if now is None else now
    api_up, model_loaded, active_version = probe_api(api_url, timeout=timeout)

    req_rate = query_prometheus_scalar(
        prometheus_url,
        'sum(rate(api_requests_total{endpoint="/predict"}[1m]))',
        timeout=timeout,
    )
    err_rate = query_prometheus_scalar(
        prometheus_url,
        "sum(rate(api_prediction_errors_total[1m])) / "
        'clamp_min(sum(rate(api_requests_total{endpoint="/predict"}[1m])), 1e-6)',
        timeout=timeout,
    )
    p95_latency = query_prometheus_scalar(
        prometheus_url,
        "histogram_quantile(0.95, "
        'sum(rate(api_request_latency_seconds_bucket{endpoint="/predict"}[1m])) by (le))',
        timeout=timeout,
    )
    pred_mean = query_prometheus_scalar(
        prometheus_url,
        "sum(rate(api_prediction_value_sum[5m])) / "
        "clamp_min(sum(rate(api_prediction_value_count[5m])), 1e-6)",
        timeout=timeout,
    )

    return HealthSnapshot(
        timestamp=ts,
        api_up=api_up,
        model_loaded=model_loaded,
        active_version=active_version,
        request_rate=req_rate,
        error_rate=err_rate,
        p95_latency_seconds=p95_latency,
        prediction_mean=pred_mean,
    )
