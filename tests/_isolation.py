"""Fail-closed isolation for the whole test session.

``conftest.py`` imports and installs this before anything else, so the guard is active
during test collection as well as execution. It:

* removes AGENT_CANARY_* variables from the process environment and makes ``Settings``
  ignore any ``.env`` file, so a developer's endpoint or live-authorization flag can
  never reach a test;
* blocks non-loopback sockets and DNS, subprocess creation (Azure CLI), and construction
  of OpenAI/Azure OpenAI SDK clients, recording every attempt.

Attempts are recorded even when production code swallows the exception, and an
autouse fixture in conftest.py fails any test that triggered an unexpected one.
"""

from __future__ import annotations

import contextlib
import os
import socket
import subprocess
import sys

_LOOPBACK = {"127.0.0.1", "::1", "localhost", "", None}

BLOCKED_ATTEMPTS: list[tuple[str, str]] = []
EXPECTED_COUNT = 0  # attempts deliberately provoked by the guard's own tests
INSTALLED = False
INSTALLED_BEFORE_TEST_MODULES = False


class ExternalAccessBlocked(OSError):
    """Raised when a test tries to reach the network, run a subprocess, or build a live client."""


def _record(kind: str, target: object) -> None:
    BLOCKED_ATTEMPTS.append((kind, str(target)))


def _host(address: object) -> object:
    return address[0] if isinstance(address, tuple) and address else address


def _guard_connect(original):
    def guarded(self, address, *args, **kwargs):
        if _host(address) not in _LOOPBACK:
            _record("connect", _host(address))
            raise ExternalAccessBlocked("External network connection blocked by the test guard.")
        return original(self, address, *args, **kwargs)

    return guarded


def _guard_dns(original, kind):
    def guarded(host, *args, **kwargs):
        if host not in _LOOPBACK:
            _record(kind, host)
            raise ExternalAccessBlocked("External DNS resolution blocked by the test guard.")
        return original(host, *args, **kwargs)

    return guarded


def _blocker(kind: str):
    def blocked(*args, **kwargs):
        _record(kind, "")
        raise ExternalAccessBlocked(f"{kind} blocked by the test guard.")

    return blocked


def install() -> None:
    global INSTALLED, INSTALLED_BEFORE_TEST_MODULES
    if INSTALLED:
        return
    INSTALLED_BEFORE_TEST_MODULES = not any(name.startswith("test_") for name in sys.modules)

    for key in [k for k in os.environ if k.upper().startswith("AGENT_CANARY_")]:
        os.environ.pop(key)

    socket.socket.connect = _guard_connect(socket.socket.connect)
    socket.socket.connect_ex = _guard_connect(socket.socket.connect_ex)
    socket.getaddrinfo = _guard_dns(socket.getaddrinfo, "dns")
    socket.gethostbyname = _guard_dns(socket.gethostbyname, "dns")
    socket.gethostbyname_ex = _guard_dns(socket.gethostbyname_ex, "dns")
    subprocess.Popen.__init__ = _blocker("subprocess")
    os.system = _blocker("os.system")
    if hasattr(os, "startfile"):
        os.startfile = _blocker("os.startfile")

    import openai

    for name in ("OpenAI", "AsyncOpenAI", "AzureOpenAI", "AsyncAzureOpenAI"):
        cls = getattr(openai, name, None)
        if cls is not None:
            cls.__init__ = _blocker("openai-client")

    # Imported only now, after the guards exist.
    from agent_canary.shared.config import Settings

    Settings.model_config["env_file"] = None
    INSTALLED = True


@contextlib.contextmanager
def expect_blocked():
    """Mark attempts made inside the block as deliberate (used only by the guard's own tests)."""
    global EXPECTED_COUNT
    before = len(BLOCKED_ATTEMPTS)
    try:
        yield
    finally:
        EXPECTED_COUNT += len(BLOCKED_ATTEMPTS) - before
