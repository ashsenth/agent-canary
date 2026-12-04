import json
import logging
import subprocess
from types import SimpleNamespace

import httpx
import openai
import pytest

from agent_canary.shared.auth import AzureCliTokenProvider
from agent_canary.shared.errors import (
    ModelAuthError,
    ModelError,
    ModelRateLimitError,
    ModelUnavailableError,
)
from agent_canary.shared.model_client import FoundryModelClient

SECRET = "eyJ-test-secret-token"


class FakeRunner:
    def __init__(self, tokens, returncode=0, expires_in=3600, clock=None):
        self.tokens = list(tokens)
        self.calls = []
        self.returncode = returncode
        self.expires_in = expires_in
        self.clock = clock

    def __call__(self, cmd, **kwargs):
        self.calls.append((cmd, kwargs))
        now = self.clock() if self.clock else 0
        if self.returncode != 0:
            return SimpleNamespace(returncode=self.returncode, stdout="", stderr=f"boom {SECRET}")
        out = json.dumps({"accessToken": self.tokens.pop(0), "expires_on": now + self.expires_in})
        return SimpleNamespace(returncode=0, stdout=out, stderr="")


class Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now


def test_token_provider_uses_az_cmd_without_shell():
    clock = Clock()
    runner = FakeRunner(["t1"], clock=clock)
    provider = AzureCliTokenProvider("https://ai.azure.com", runner=runner, clock=clock, az_path="C:/x/az.cmd")
    assert provider.get_token() == "t1"
    cmd, kwargs = runner.calls[0]
    assert cmd[0] == "C:/x/az.cmd" and "https://ai.azure.com" in cmd
    assert not kwargs.get("shell") and kwargs["timeout"] > 0


def test_token_cached_then_refreshed_near_expiry():
    clock = Clock()
    runner = FakeRunner(["t1", "t2", "t3"], clock=clock)
    provider = AzureCliTokenProvider("s", runner=runner, clock=clock, az_path="az", refresh_margin_seconds=300)
    assert provider.get_token() == "t1"
    assert provider.get_token() == "t1"
    assert len(runner.calls) == 1
    clock.now += 3600 - 299  # inside the refresh margin
    runner.clock = clock
    assert provider.get_token() == "t2"
    assert provider.get_token(force_refresh=True) == "t3"


def test_az_failure_raises_without_leaking_stderr(caplog):
    provider = AzureCliTokenProvider("s", runner=FakeRunner([], returncode=1), az_path="az")
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(ModelAuthError) as exc:
            provider.get_token()
    assert SECRET not in str(exc.value) and SECRET not in caplog.text


def test_missing_az_and_runner_errors(monkeypatch):
    monkeypatch.setattr("agent_canary.shared.auth.resolve_az_executable", lambda: None)
    fake_runner = FakeRunner([])  # an injected runner: the real Azure CLI is never involved
    with pytest.raises(ModelAuthError):
        AzureCliTokenProvider("s", runner=fake_runner).get_token()

    def raising(*a, **k):
        raise subprocess.TimeoutExpired("az", 1)

    with pytest.raises(ModelAuthError):
        AzureCliTokenProvider("s", runner=raising, az_path="az").get_token()


class StaticTokens:
    def __init__(self, *tokens):
        self.tokens = list(tokens)
        self.force_calls = 0

    def get_token(self, force_refresh=False):
        if force_refresh:
            self.force_calls += 1
            if len(self.tokens) > 1:
                self.tokens.pop(0)
        return self.tokens[0]


def _status_error(cls, status):
    request = httpx.Request("POST", "https://example.invalid/openai/v1/responses")
    return cls("provider detail " + SECRET, response=httpx.Response(status, request=request), body=None)


def _client_with(behaviors, tokens, factory_log=None):
    def factory(**kwargs):
        if factory_log is not None:
            factory_log.append(kwargs)

        def create(**request):
            behavior = behaviors.pop(0)
            if isinstance(behavior, Exception):
                raise behavior
            return behavior

        return SimpleNamespace(responses=SimpleNamespace(create=create))

    return FoundryModelClient(
        endpoint="https://example.invalid/openai/v1/",
        deployment="dep",
        token_provider=tokens,
        live_authorized=True,  # explicit; the SDK client itself is a fake injected through client_factory
        client_factory=factory,
    )


def _response(text="hi", calls=()):
    return SimpleNamespace(
        output_text=text,
        output=[SimpleNamespace(type="function_call", call_id=c[0], name=c[1], arguments=c[2]) for c in calls],
    )


def test_foundry_client_normalizes_text_and_tool_calls():
    client = _client_with([_response("", [("c1", "get_account_status", '{"account_id":"ACCT-1042"}')])], StaticTokens("a"))
    result = client.generate(instructions="i", input_items=[], tools=[])
    assert result.tool_calls[0].call_id == "c1" and result.tool_calls[0].name == "get_account_status"
    assert _client_with([_response("hello")], StaticTokens("a")).generate(
        instructions="i", input_items=[], tools=[]
    ).output_text == "hello"


def test_auth_error_refreshes_token_once_and_rebuilds_client():
    log = []
    tokens = StaticTokens("old", "new")
    client = _client_with([_status_error(openai.AuthenticationError, 401), _response("ok")], tokens, log)
    assert client.generate(instructions="i", input_items=[], tools=[]).output_text == "ok"
    assert tokens.force_calls == 1
    assert [k["api_key"] for k in log] == ["old", "new"]


@pytest.mark.parametrize(
    "error, expected",
    [
        (_status_error(openai.AuthenticationError, 401), ModelAuthError),
        (_status_error(openai.PermissionDeniedError, 403), ModelAuthError),
        (_status_error(openai.RateLimitError, 429), ModelRateLimitError),
        (_status_error(openai.InternalServerError, 500), ModelError),
        (openai.APITimeoutError(request=httpx.Request("POST", "https://example.invalid")), ModelUnavailableError),
        (openai.APIConnectionError(request=httpx.Request("POST", "https://example.invalid")), ModelUnavailableError),
    ],
)
def test_sdk_errors_are_mapped_and_sanitized(error, expected, caplog):
    behaviors = [error, error]  # auth errors trigger one refresh retry
    client = _client_with(behaviors, StaticTokens("a"))
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(expected) as exc:
            client.generate(instructions="i", input_items=[], tools=[])
    assert SECRET not in str(exc.value) and SECRET not in caplog.text
