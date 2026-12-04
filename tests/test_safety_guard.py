"""The isolation guard itself: it must be early, strict, and impossible to satisfy by swallowing errors."""

import os
import socket
import subprocess

import _isolation
import openai
import pytest
from _isolation import ExternalAccessBlocked, expect_blocked

from agent_canary.shared.config import Settings


def test_guard_was_installed_before_any_test_module_was_collected():
    assert _isolation.INSTALLED and _isolation.INSTALLED_BEFORE_TEST_MODULES
    assert socket.socket.connect.__name__ == "guarded"
    assert subprocess.Popen.__init__.__name__ == "blocked"


def test_external_connections_are_rejected_without_a_real_attempt():
    before = len(_isolation.BLOCKED_ATTEMPTS)
    with expect_blocked():
        with pytest.raises(ExternalAccessBlocked):
            socket.create_connection(("example.com", 443), timeout=1)  # DNS is refused first
        with pytest.raises(ExternalAccessBlocked):
            socket.socket().connect(("93.184.216.34", 80))  # a literal address is refused too
    assert [kind for kind, _ in _isolation.BLOCKED_ATTEMPTS[before:]] == ["dns", "connect"]


def test_swallowed_errors_are_still_recorded():
    before = len(_isolation.BLOCKED_ATTEMPTS)
    with expect_blocked():
        try:
            socket.create_connection(("login.microsoftonline.com", 443), timeout=1)
        except OSError:
            pass  # production code that catches OSError cannot hide the attempt
    assert len(_isolation.BLOCKED_ATTEMPTS) == before + 1


def test_loopback_still_works():
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    client = socket.socket()
    client.connect(server.getsockname())
    client.close()
    server.close()


def test_azure_cli_and_other_subprocesses_are_blocked():
    with expect_blocked():
        with pytest.raises(ExternalAccessBlocked):
            subprocess.run(["az.cmd", "account", "get-access-token"], check=False)
        with pytest.raises(ExternalAccessBlocked):
            os.system("echo blocked")


@pytest.mark.parametrize("name", ["OpenAI", "AsyncOpenAI", "AzureOpenAI"])
def test_sdk_clients_cannot_be_constructed(name):
    with expect_blocked():
        with pytest.raises(ExternalAccessBlocked):
            getattr(openai, name)(api_key="placeholder", base_url="https://example.invalid/v1/")


def test_environment_is_scrubbed_of_agent_canary_settings():
    assert not [k for k in os.environ if k.upper().startswith("AGENT_CANARY_")]


def test_a_populated_dotenv_is_never_read(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text(
        "AGENT_CANARY_FOUNDRY_ENDPOINT=https://example.invalid/openai/v1/\nAGENT_CANARY_ALLOW_LIVE=1\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    settings = Settings()
    assert settings.foundry_endpoint is None and settings.allow_live == "" and not settings.live_authorized


def test_explicit_environment_variables_still_work_for_tests(monkeypatch):
    monkeypatch.setenv("AGENT_CANARY_FOUNDRY_ENDPOINT", "https://example.invalid/openai/v1/")
    assert Settings().foundry_endpoint == "https://example.invalid/openai/v1/"
    assert not Settings().live_authorized  # an endpoint never implies authorization
