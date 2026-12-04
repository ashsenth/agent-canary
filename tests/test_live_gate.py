"""Default-deny live gate: an endpoint alone never creates a billable client."""

import logging

import pytest
from fastapi.testclient import TestClient

from agent_canary.api import app as app_module
from agent_canary.api.app import create_app
from agent_canary.agent import support_agent
from agent_canary.agent.support_agent import build_agent
from agent_canary.shared import model_client as model_client_module
from agent_canary.shared.auth import AzureCliTokenProvider
from agent_canary.shared.config import REPO_ROOT, Settings
from agent_canary.shared.errors import LiveNotAuthorizedError
from agent_canary.shared.live_gate import is_live_authorized
from agent_canary.shared.model_client import FoundryModelClient, ModelResult

ENDPOINT = "https://example.invalid/openai/v1/"


class RecordingFoundry:
    """Stands in for FoundryModelClient so the construction path can be exercised without Azure."""

    instances: list = []

    def __init__(self, **kwargs):
        type(self).instances.append(kwargs)
        self.kwargs = kwargs

    def generate(self, *, instructions, input_items, tools):
        return ModelResult("Hello from the stub model.", response_id="resp_stub_1")


@pytest.fixture
def recording(monkeypatch):
    RecordingFoundry.instances = []
    monkeypatch.setattr(support_agent, "FoundryModelClient", RecordingFoundry)
    return RecordingFoundry


@pytest.mark.parametrize("value", [None, "", " ", "0", "false", "true", "yes", "11", "on", "TRUE"])
def test_anything_but_exactly_one_denies(value):
    assert not is_live_authorized(value)


@pytest.mark.parametrize("value", ["1", " 1 "])
def test_exactly_one_authorizes(value):
    assert is_live_authorized(value)


def test_default_settings_deny():
    settings = Settings()
    assert settings.allow_live == "" and not settings.live_authorized


@pytest.mark.parametrize("value", ["", "0", "false", "true", "yes", "2"])
def test_endpoint_alone_or_wrong_values_do_not_construct_a_client(recording, value):
    settings = Settings(foundry_endpoint=ENDPOINT, allow_live=value)
    with pytest.raises(LiveNotAuthorizedError):
        build_agent(settings)
    assert recording.instances == []


def test_missing_authorization_denies_even_without_an_endpoint(recording):
    with pytest.raises(LiveNotAuthorizedError):
        build_agent(Settings())  # authorization is checked first, so nothing about configuration leaks
    assert recording.instances == []


def test_authorization_without_endpoint_is_a_configuration_error(recording):
    from agent_canary.shared.errors import ConfigurationError

    with pytest.raises(ConfigurationError):
        build_agent(Settings(allow_live="1"))
    assert recording.instances == []


def test_explicit_authorization_permits_the_construction_path_using_a_stub(recording, caplog):
    with caplog.at_level(logging.WARNING, logger="agent_canary"):
        agent = build_agent(Settings(foundry_endpoint=ENDPOINT, allow_live="1"))
    assert len(recording.instances) == 1
    assert recording.instances[0]["live_authorized"] is True and recording.instances[0]["endpoint"] == ENDPOINT
    assert "LIVE MODEL EXECUTION ENABLED" in caplog.text
    assert ENDPOINT not in caplog.text
    assert agent.run("hello").response == "Hello from the stub model."


def test_the_real_client_class_refuses_to_be_constructed_unauthorized():
    class Tokens:
        def get_token(self, force_refresh=False):
            raise AssertionError("must not be reached")

    for flag in (False, None, "1", 1):
        with pytest.raises(LiveNotAuthorizedError):
            FoundryModelClient(endpoint=ENDPOINT, deployment="d", token_provider=Tokens(), live_authorized=flag)
    with pytest.raises(TypeError):  # the flag is mandatory: there is no implicit default
        FoundryModelClient(endpoint=ENDPOINT, deployment="d", token_provider=Tokens())


def test_the_authorized_real_client_object_can_be_built_without_any_io():
    client = FoundryModelClient(endpoint=ENDPOINT, deployment="d", token_provider=AzureCliTokenProvider("s"), live_authorized=True)
    assert client is not None  # construction is lazy: no token, no SDK client, no network


def test_default_sdk_factory_and_azure_cli_provider_are_gated_too():
    with pytest.raises(LiveNotAuthorizedError):
        model_client_module._default_client_factory(base_url=ENDPOINT, api_key="x", timeout=1.0, max_retries=0)
    with pytest.raises(LiveNotAuthorizedError):
        AzureCliTokenProvider("scope").get_token()


def test_unauthorized_api_requests_return_a_safe_503(monkeypatch, recording):
    monkeypatch.setenv("AGENT_CANARY_FOUNDRY_ENDPOINT", ENDPOINT)
    monkeypatch.setenv("AGENT_CANARY_FOUNDRY_DEPLOYMENT", "secret-deployment-name")
    app_module.get_agent.cache_clear()
    try:
        response = TestClient(create_app()).post("/agent/chat", json={"message": "hi", "correlationId": "gate-1"})
    finally:
        app_module.get_agent.cache_clear()
    assert response.status_code == 503
    body = response.json()
    assert body["error"]["code"] == "LIVE_NOT_AUTHORIZED" and body["correlationId"] == "gate-1"
    assert "example.invalid" not in response.text and "secret-deployment-name" not in response.text
    assert recording.instances == []


def test_authorized_api_path_uses_the_stub_not_azure(monkeypatch, recording):
    monkeypatch.setenv("AGENT_CANARY_FOUNDRY_ENDPOINT", ENDPOINT)
    monkeypatch.setenv("AGENT_CANARY_ALLOW_LIVE", "1")
    app_module.get_agent.cache_clear()
    try:
        response = TestClient(create_app()).post("/agent/chat", json={"message": "hi"})
    finally:
        app_module.get_agent.cache_clear()
    assert response.status_code == 200
    body = response.json()
    assert body["response"] == "Hello from the stub model."
    assert body["modelResponseIds"] == ["resp_stub_1"]
    assert len(recording.instances) == 1


def test_injected_offline_clients_need_no_authorization(make_agent):
    from conftest import text

    agent, _ = make_agent([text("fine")])
    assert agent.run("hi").response == "fine"
    assert build_agent(Settings(), model_client=agent._model).metadata.model_provenance == "injected"


def test_startup_warns_when_live_is_enabled(monkeypatch, caplog):
    monkeypatch.setenv("AGENT_CANARY_ALLOW_LIVE", "1")
    with caplog.at_level(logging.WARNING, logger="agent_canary"):
        create_app()
    assert "LIVE MODEL EXECUTION IS AUTHORIZED" in caplog.text
    caplog.clear()
    monkeypatch.delenv("AGENT_CANARY_ALLOW_LIVE")
    with caplog.at_level(logging.WARNING, logger="agent_canary"):
        create_app()
    assert "LIVE MODEL EXECUTION" not in caplog.text


def test_foundry_connection_script_is_gated_statically():
    # Read as text only; the script is never imported or executed.
    source = (REPO_ROOT / "scripts" / "test_foundry_connection.py").read_text(encoding="utf-8-sig")
    gate = source.index("AGENT_CANARY_ALLOW_LIVE")
    assert gate < source.index("OpenAI(") and gate < source.index("get_token()")
