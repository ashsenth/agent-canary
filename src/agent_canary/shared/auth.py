"""Azure CLI token provider (local development only).

Uses the Azure CLI through subprocess so that no native-compiled packages
(such as azure-identity/cryptography) are required on Windows ARM64.
Managed identity for hosted deployments is a later concern.
Tokens are held in memory only and are never logged or returned in errors.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import threading
import time
from datetime import datetime
from typing import Any, Callable, Protocol

from agent_canary.shared.config import Settings
from agent_canary.shared.errors import ModelAuthError
from agent_canary.shared.live_gate import require_live_authorization

logger = logging.getLogger(__name__)

_FALLBACK_LIFETIME_SECONDS = 300.0


class TokenProvider(Protocol):
    def get_token(self, force_refresh: bool = False) -> str: ...


def resolve_az_executable() -> str | None:
    """Resolve the Azure CLI. On Windows the executable is az.cmd, not az."""
    return shutil.which("az.cmd") or shutil.which("az")


class AzureCliTokenProvider:
    def __init__(
        self,
        scope: str,
        *,
        refresh_margin_seconds: float = 300.0,
        timeout_seconds: float = 30.0,
        runner: Callable[..., Any] | None = None,
        clock: Callable[[], float] = time.time,
        az_path: str | None = None,
    ) -> None:
        self._scope = scope
        self._margin = refresh_margin_seconds
        self._timeout = timeout_seconds
        # None means the real Azure CLI through subprocess.run, which is live-gated.
        # An injected runner (tests) is a deliberate substitution and bypasses nothing live.
        self._runner = runner
        self._clock = clock
        self._az_path = az_path
        self._lock = threading.Lock()
        self._token: str | None = None
        self._expires_at = 0.0

    def get_token(self, force_refresh: bool = False) -> str:
        with self._lock:
            if (
                force_refresh
                or self._token is None
                or self._clock() >= self._expires_at - self._margin
            ):
                self._token, self._expires_at = self._fetch()
            return self._token

    def _fetch(self) -> tuple[str, float]:
        runner = self._runner
        if runner is None:
            # The real Azure CLI is only ever invoked for authorized live execution.
            require_live_authorization(Settings().allow_live)
            runner = subprocess.run
        az = self._az_path or resolve_az_executable()
        if not az:
            raise ModelAuthError("Azure CLI (az.cmd) was not found on PATH.")
        try:
            completed = runner(
                [az, "account", "get-access-token", "--resource", self._scope, "--output", "json"],
                capture_output=True,
                text=True,
                check=False,
                timeout=self._timeout,
            )
        except (OSError, subprocess.SubprocessError):
            logger.warning("Azure CLI token request failed to execute")
            raise ModelAuthError("Azure CLI token request failed.") from None
        if completed.returncode != 0:
            logger.warning("Azure CLI token request returned exit code %s", completed.returncode)
            raise ModelAuthError("Azure CLI token request failed; run 'az login'.")
        try:
            payload = json.loads(completed.stdout)
            token = payload["accessToken"]
            if not isinstance(token, str) or not token:
                raise ValueError("empty token")
        except (ValueError, KeyError, TypeError):
            raise ModelAuthError("Azure CLI returned an unexpected token response.") from None
        return token, self._parse_expiry(payload)

    def _parse_expiry(self, payload: dict[str, Any]) -> float:
        epoch = payload.get("expires_on")
        if isinstance(epoch, (int, float)):
            return float(epoch)
        text = payload.get("expiresOn")
        if isinstance(text, str):
            try:
                # Azure CLI emits local time without a zone.
                return datetime.strptime(text[:19], "%Y-%m-%d %H:%M:%S").timestamp()
            except ValueError:
                pass
        return self._clock() + _FALLBACK_LIFETIME_SECONDS
