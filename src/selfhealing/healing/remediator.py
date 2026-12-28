"""Controlled remediation executors for model reload and MLflow alias rollback."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass

from selfhealing.healing.monitor import probe_api
from selfhealing.healing.policy import HealingAction, HealingDecision

HttpPostFn = Callable[[str, dict[str, str], float], tuple[int, dict]]
ReadyProbeFn = Callable[[str, float], tuple[bool, bool, str | None]]
AliasSwitchFn = Callable[[str, str, str], None]
VersionListFn = Callable[[str], list[str]]


@dataclass(frozen=True)
class RemediationResult:
    action: HealingAction
    executed: bool
    verified: bool
    target_version: str | None
    message: str


def _default_http_post(url: str, headers: dict[str, str], timeout: float) -> tuple[int, dict]:
    request = urllib.request.Request(url, data=b"", headers=headers, method="POST")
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


class Remediator:
    """Applies bounded, auditable recovery actions against the serving API and MLflow."""

    def __init__(
        self,
        api_url: str,
        mlflow_tracking_uri: str,
        model_name: str,
        model_alias: str,
        admin_token: str | None = None,
        timeout_seconds: float = 5.0,
        verify_timeout_seconds: float = 10.0,
        dry_run: bool = False,
        http_post: HttpPostFn | None = None,
        ready_probe: ReadyProbeFn | None = None,
        alias_switcher: AliasSwitchFn | None = None,
        version_lister: VersionListFn | None = None,
    ) -> None:
        self.api_url = api_url.rstrip("/")
        self.mlflow_tracking_uri = mlflow_tracking_uri
        self.model_name = model_name
        self.model_alias = model_alias
        self.admin_token = admin_token
        self.timeout_seconds = timeout_seconds
        self.verify_timeout_seconds = verify_timeout_seconds
        self.dry_run = dry_run
        self._http_post = http_post or _default_http_post
        self._ready_probe = ready_probe or probe_api
        self._alias_switcher = alias_switcher or self._switch_mlflow_alias
        self._version_lister = version_lister or self._list_mlflow_versions

    def _headers(self) -> dict[str, str]:
        if self.admin_token:
            return {"X-Admin-Token": self.admin_token}
        return {}

    def _switch_mlflow_alias(self, model_name: str, alias: str, version: str) -> None:
        from mlflow import MlflowClient

        client = MlflowClient(tracking_uri=self.mlflow_tracking_uri)
        client.set_registered_model_alias(model_name, alias, str(version))

    def _list_mlflow_versions(self, model_name: str) -> list[str]:
        from mlflow import MlflowClient

        client = MlflowClient(tracking_uri=self.mlflow_tracking_uri)
        versions = client.search_model_versions(f"name='{model_name}'")
        return sorted((str(v.version) for v in versions), key=lambda v: int(v), reverse=True)

    def find_rollback_version(self, current_version: str | None) -> str | None:
        try:
            candidates = self._version_lister(self.model_name)
        except Exception:
            return None
        for version in candidates:
            if version != current_version:
                return version
        return None

    def _verify_ready(self, expected_version: str | None = None) -> tuple[bool, str]:
        deadline = time.monotonic() + self.verify_timeout_seconds
        while True:
            api_up, model_loaded, active_version = self._ready_probe(
                self.api_url, self.timeout_seconds
            )
            if (
                api_up
                and model_loaded
                and (expected_version is None or active_version == expected_version)
            ):
                return True, f"ready with model v{active_version}"
            if time.monotonic() >= deadline:
                return False, (
                    f"verification failed (api_up={api_up}, model_loaded={model_loaded}, "
                    f"active_version={active_version}, expected={expected_version})"
                )
            time.sleep(0.5)

    def _reload_api(self) -> tuple[bool, str]:
        url = f"{self.api_url}/admin/reload"
        try:
            status, payload = self._http_post(url, self._headers(), self.timeout_seconds)
        except (OSError, ValueError, urllib.error.URLError) as exc:
            return False, f"reload request failed: {exc}"
        if status != 200:
            return False, f"reload returned HTTP {status}: {payload}"
        return True, f"reloaded v{payload.get('model_version')}"

    def execute(self, decision: HealingDecision) -> RemediationResult:
        if decision.action not in (HealingAction.RELOAD_MODEL, HealingAction.ROLLBACK_MODEL):
            return RemediationResult(
                action=decision.action,
                executed=False,
                verified=False,
                target_version=decision.target_version,
                message=f"no remediation executed for {decision.action.value} ({decision.reason})",
            )

        if self.dry_run:
            return RemediationResult(
                action=decision.action,
                executed=False,
                verified=False,
                target_version=decision.target_version,
                message=f"dry-run: would execute {decision.action.value} ({decision.reason})",
            )

        if decision.action == HealingAction.ROLLBACK_MODEL:
            if not decision.target_version:
                return RemediationResult(
                    action=decision.action,
                    executed=False,
                    verified=False,
                    target_version=None,
                    message="rollback skipped: no target_version provided",
                )
            try:
                self._alias_switcher(self.model_name, self.model_alias, decision.target_version)
            except Exception as exc:
                return RemediationResult(
                    action=decision.action,
                    executed=False,
                    verified=False,
                    target_version=decision.target_version,
                    message=f"rollback alias switch failed: {exc}",
                )

            reloaded, reload_msg = self._reload_api()
            if not reloaded:
                return RemediationResult(
                    action=decision.action,
                    executed=True,
                    verified=False,
                    target_version=decision.target_version,
                    message=f"alias moved to v{decision.target_version}, but {reload_msg}",
                )
            verified, verify_msg = self._verify_ready(expected_version=decision.target_version)
            return RemediationResult(
                action=decision.action,
                executed=True,
                verified=verified,
                target_version=decision.target_version,
                message=f"rollback to v{decision.target_version}: {verify_msg}",
            )

        reloaded, reload_msg = self._reload_api()
        if not reloaded:
            return RemediationResult(
                action=decision.action,
                executed=True,
                verified=False,
                target_version=decision.target_version,
                message=reload_msg,
            )
        verified, verify_msg = self._verify_ready()
        return RemediationResult(
            action=decision.action,
            executed=True,
            verified=verified,
            target_version=decision.target_version,
            message=f"{reload_msg}; {verify_msg}",
        )
