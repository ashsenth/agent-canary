"""Authorized and unauthorized live paths, traced through all four layers with every external effect mocked.

The layers are: build_agent -> FoundryModelClient -> SDK client factory -> Azure CLI token provider.
Mocked boundaries (nothing real is ever reached; the isolation guard stays active):
* ``subprocess.run`` is replaced, so ``az``/``az.cmd`` is never executed;
* ``model_client.OpenAI`` is replaced, so no SDK client or network access exists.
"""

import json
import logging
import subprocess
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from agent_canary.agent.support_agent import build_agent
from agent_canary.api import app as app_module
from agent_canary.api.app import create_app
from agent_canary.shared import auth, model_client as mc
from agent_canary.shared.auth import AzureCliTokenProvider
from agent_canary.shared.config import Settings
from agent_canary.shared.errors import LiveNotAuthorizedError

from conftest import FakeModelClient, text

ENDPOINT = "https://example.invalid/openai/v1/"
TOKEN = "synthetic-token-not-real"


class Boundaries:
    def __init__(self):
        self.az_calls: list = []
        self.sdk_inits: list = []
        self.sdk_requests: list = []

    def untouched(self) -> bool:
        return not (self.az_calls or self.sdk_inits or self.sdk_requests)


@pytest.fixture
def boundaries(monkeypatch):
    b = Boundaries()

    def fake_run(cmd, **kwargs):
        b.az_calls.append(cmd)
        out = json.dumps({"accessToken": TOKEN, "expires_on": int(time.time()) + 3600})
        return SimpleNamespace(returncode=0, stdout=out, stderr="")

    class FakeOpenAI:
        def __init__(self, **kwargs):
            b.sdk_inits.append(kwargs)
            self.responses = SimpleNamespace(create=self._create)

        def _create(self, **request):
            b.sdk_requests.append(request)
            return SimpleNamespace(
                status="completed", id="resp_synthetic_1", output=[], output_text="Hello from the stubbed SDK."
            )

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(auth, "resolve_az_executable", lambda: "C:/synthetic/az.cmd")
    monkeypatch.setattr(mc, "OpenAI", FakeOpenAI)
    return b


@pytest.fixture
def endpoint_only(monkeypatch):
    monkeypatch.setenv("AGENT_CANARY_FOUNDRY_ENDPOINT", ENDPOINT)
    monkeypatch.setenv("AGENT_CANARY_FOUNDRY_DEPLOYMENT", "synthetic-deployment")


@pytest.fixture
def authorized(endpoint_only, monkeypatch):
    monkeypatch.setenv("AGENT_CANARY_ALLOW_LIVE", "1")


# ---- authorized: every layer agrees and reaches its (mocked) boundary --------------------

def test_authorized_environment_reaches_the_token_and_sdk_boundaries(authorized, boundaries, caplog):
    with caplog.at_level(logging.WARNING, logger="agent_canary"):
        agent = build_agent()
    result = agent.run("hello", correlation_id="wire-1")

    assert result.response == "Hello from the stubbed SDK."
    assert result.model_response_ids == ["resp_synthetic_1"]
    assert agent.metadata.model_provenance == "foundry" and agent.metadata.deployment == "synthetic-deployment"

    assert len(boundaries.az_calls) == 1
    cmd = boundaries.az_calls[0]
    assert cmd[0] == "C:/synthetic/az.cmd" and "get-access-token" in cmd and "https://ai.azure.com" in cmd
    assert len(boundaries.sdk_inits) == 1
    assert boundaries.sdk_inits[0]["base_url"] == ENDPOINT and boundaries.sdk_inits[0]["api_key"] == TOKEN
    assert len(boundaries.sdk_requests) == 1 and boundaries.sdk_requests[0]["model"] == "synthetic-deployment"
    assert "LIVE MODEL EXECUTION ENABLED" in caplog.text
    assert TOKEN not in caplog.text and ENDPOINT not in caplog.text


def test_the_sdk_factory_layer_reaches_the_sdk_when_authorized(authorized, boundaries):
    client = mc._default_client_factory(base_url=ENDPOINT, api_key="k", timeout=1.0, max_retries=0)
    assert client is not None and len(boundaries.sdk_inits) == 1


def test_the_token_layer_reaches_the_azure_cli_boundary_when_authorized(authorized, boundaries):
    assert AzureCliTokenProvider("https://ai.azure.com").get_token() == TOKEN
    assert len(boundaries.az_calls) == 1


# ---- unauthorized: nothing reaches any boundary -------------------------------------------

@pytest.mark.parametrize("value", [None, "", "0", "false", "true", "yes", "2", "11"])
def test_an_endpoint_without_exact_authorization_cannot_reach_any_boundary(endpoint_only, boundaries, monkeypatch, value):
    if value is not None:
        monkeypatch.setenv("AGENT_CANARY_ALLOW_LIVE", value)
    with pytest.raises(LiveNotAuthorizedError):
        build_agent()
    assert boundaries.untouched()


def test_unauthorized_api_requests_fail_before_sdk_construction_or_authentication(endpoint_only, boundaries):
    app_module.get_agent.cache_clear()
    try:
        client = TestClient(create_app())
        response = client.post("/agent/chat", json={"message": "hi", "correlationId": "wire-2"})
        assert client.get("/health").status_code == 200
    finally:
        app_module.get_agent.cache_clear()
    assert response.status_code == 503 and response.json()["error"]["code"] == "LIVE_NOT_AUTHORIZED"
    assert "example.invalid" not in response.text and "synthetic-deployment" not in response.text
    assert boundaries.untouched()


def test_the_sdk_factory_and_token_layers_refuse_when_unauthorized(endpoint_only, boundaries):
    with pytest.raises(LiveNotAuthorizedError):
        mc._default_client_factory(base_url=ENDPOINT, api_key="k", timeout=1.0, max_retries=0)
    with pytest.raises(LiveNotAuthorizedError):
        AzureCliTokenProvider("scope").get_token()
    assert boundaries.untouched()


# ---- layer consistency --------------------------------------------------------------------

def test_programmatic_only_authorization_fails_closed_at_the_token_layer(endpoint_only, boundaries):
    """Documented behavior: the SDK factory and token provider read the real configuration source
    (environment / .env), exactly as build_agent() does in production. Authorizing only a Settings
    object passed to build_agent therefore constructs the agent but never reaches Azure."""
    agent = build_agent(Settings(foundry_endpoint=ENDPOINT, allow_live="1"))
    assert agent.metadata.model_provenance == "foundry"  # layers 1 and 2 accept it
    with pytest.raises(LiveNotAuthorizedError):  # layer 4 (first token request) refuses
        agent.run("hello")
    assert boundaries.untouched()


def test_every_layer_reads_the_same_source_in_the_production_startup_path(authorized, boundaries):
    # build_agent() with no arguments and the two layers it relies on all see the same authorization.
    assert build_agent().metadata.model_provenance == "foundry"
    assert AzureCliTokenProvider("scope").get_token() == TOKEN
    assert mc._default_client_factory(base_url=ENDPOINT, api_key="k", timeout=1.0, max_retries=0) is not None


# ---- injected substitutes remain usable ---------------------------------------------------

def test_injected_offline_clients_work_without_authorization_and_touch_no_boundary(endpoint_only, boundaries):
    agent = build_agent(model_client=FakeModelClient([text("offline answer")]))
    assert agent.run("hi").response == "offline answer" and agent.metadata.model_provenance == "injected"
    assert boundaries.untouched()


def test_an_injected_token_runner_is_independent_of_the_environment(boundaries):
    seen = []

    def runner(cmd, **kwargs):
        seen.append(cmd)
        return SimpleNamespace(returncode=0, stdout=json.dumps({"accessToken": "injected-token"}), stderr="")

    provider = AzureCliTokenProvider("scope", runner=runner, az_path="C:/synthetic/az.cmd")
    assert provider.get_token() == "injected-token" and len(seen) == 1
    assert boundaries.az_calls == []  # the (mocked) real subprocess.run was not used


def test_monkeypatching_subprocess_run_cannot_disable_the_token_gate(endpoint_only, boundaries):
    # The gate depends on "no runner injected", not on comparing against subprocess.run.
    with pytest.raises(LiveNotAuthorizedError):
        AzureCliTokenProvider("scope").get_token()
    assert boundaries.az_calls == []


# ---- synthetic .env-style configuration (explicit temp file; the real .env is never read) ----

@pytest.mark.parametrize(
    "lines, authorized_expected",
    [
        (["AGENT_CANARY_FOUNDRY_ENDPOINT=https://example.invalid/openai/v1/"], False),
        (["AGENT_CANARY_FOUNDRY_ENDPOINT=https://example.invalid/openai/v1/", "AGENT_CANARY_FOUNDRY_DEPLOYMENT=d"], False),
        (["AGENT_CANARY_FOUNDRY_ENDPOINT=https://example.invalid/openai/v1/", "AGENT_CANARY_ALLOW_LIVE=true"], False),
        (["AGENT_CANARY_FOUNDRY_ENDPOINT=https://example.invalid/openai/v1/", "AGENT_CANARY_ALLOW_LIVE=0"], False),
        (["AGENT_CANARY_FOUNDRY_ENDPOINT=https://example.invalid/openai/v1/", "AGENT_CANARY_ALLOW_LIVE="], False),
        (["AGENT_CANARY_FOUNDRY_ENDPOINT=https://example.invalid/openai/v1/", "AGENT_CANARY_ALLOW_LIVE=1"], True),
        (["AGENT_CANARY_FOUNDRY_ENDPOINT=https://example.invalid/openai/v1/", 'AGENT_CANARY_ALLOW_LIVE="1"'], True),
    ],
)
def test_dotenv_style_configuration_is_interpreted_correctly(tmp_path, boundaries, lines, authorized_expected):
    env_file = tmp_path / "synthetic.env"
    env_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    settings = Settings(_env_file=env_file)
    assert settings.foundry_endpoint == ENDPOINT
    assert settings.live_authorized is authorized_expected
    if authorized_expected:
        assert build_agent(settings).metadata.model_provenance == "foundry"
    else:
        with pytest.raises(LiveNotAuthorizedError):
            build_agent(settings)
    assert boundaries.untouched()  # constructing (or refusing) an agent performs no I/O
