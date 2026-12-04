import pytest
from fastapi.testclient import TestClient

from agent_canary.api.app import agent_provider, create_app
from agent_canary.shared.errors import (
    AgentLoopError,
    ConfigurationError,
    ModelAuthError,
    ModelError,
    ModelRateLimitError,
)

from conftest import text, tool_call


@pytest.fixture
def client_for(make_agent):
    def _build(script):
        agent, _ = make_agent(script)
        app = create_app()
        app.dependency_overrides[agent_provider] = lambda: (lambda: agent)
        return TestClient(app)

    return _build


def test_health():
    body = TestClient(create_app()).get("/health").json()
    assert body["status"] == "healthy"
    assert body["service"] and body["timestampUtc"]
    assert "behavior" not in str(body).lower()


def test_health_does_not_need_agent_or_model():
    app = create_app()

    def boom():
        raise AssertionError("agent must not be touched by /health")

    app.dependency_overrides[agent_provider] = boom
    assert TestClient(app).get("/health").status_code == 200


def test_chat_schema_and_generated_correlation_id(client_for):
    client = client_for([text("Yes. [POL-RETURNS-001]")])
    response = client.post("/agent/chat", json={"message": "Can I return a defective device within 30 days?"})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {
        "correlationId", "response", "toolCalls", "policyReferences", "citedPolicyIds", "metadata",
        "modelResponseIds", "durationMs",
    }
    assert len(body["correlationId"]) >= 32
    assert body["policyReferences"][0]["policyId"] == "POL-RETURNS-001"
    assert body["toolCalls"] == []
    assert isinstance(body["durationMs"], int) and body["durationMs"] >= 0


def test_chat_preserves_correlation_id_and_records_tool_calls(client_for):
    client = client_for(
        [tool_call("get_account_status", '{"account_id": "ACCT-2048"}'), text("Not eligible. [POL-WARRANTY-001]")]
    )
    body = client.post(
        "/agent/chat", json={"message": "Check ACCT-2048", "correlationId": "test-corr-1"}
    ).json()
    assert body["correlationId"] == "test-corr-1"
    assert body["toolCalls"][0]["name"] == "get_account_status"
    assert body["toolCalls"][0]["arguments"] == {"account_id": "ACCT-2048"}
    assert body["toolCalls"][0]["result"]["eligibleForReplacement"] is False


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"message": ""},
        {"message": "   "},
        {"message": "x" * 2001},
        {"message": 5},
        {"message": "hi", "correlationId": "bad id with spaces\n"},
        {"message": "hi", "correlationId": "a" * 65},
    ],
)
def test_chat_input_validation(client_for, payload):
    assert client_for([]).post("/agent/chat", json=payload).status_code == 422


@pytest.mark.parametrize(
    "error, status, code",
    [
        (ModelAuthError("secret-token-123"), 502, "model_authentication_failed"),
        (ModelRateLimitError("x"), 429, "model_rate_limited"),
        (ModelError("x"), 502, "model_error"),
        (AgentLoopError("x"), 502, "agent_failed"),
        (ConfigurationError("endpoint https://internal.example"), 503, "agent_not_configured"),
        (RuntimeError("secret-token-123 stack detail"), 500, "internal_error"),
    ],
)
def test_chat_errors_are_predictable_and_do_not_leak(client_for, error, status, code):
    response = client_for([error]).post("/agent/chat", json={"message": "hi", "correlationId": "c-1"})
    assert response.status_code == status
    body = response.json()
    assert body["error"]["code"] == code
    assert body["correlationId"] == "c-1"
    assert "secret-token-123" not in response.text
    assert "internal.example" not in response.text
    assert "Traceback" not in response.text


def test_unconfigured_default_agent_is_denied_safely():
    # No live authorization in the (scrubbed) environment: the real build path must refuse
    # before any client, token request, or network access is attempted.
    from agent_canary.api import app as app_module

    app_module.get_agent.cache_clear()
    try:
        response = TestClient(create_app()).post("/agent/chat", json={"message": "hi"})
    finally:
        app_module.get_agent.cache_clear()
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "LIVE_NOT_AUTHORIZED"


def test_authorized_but_unconfigured_agent_returns_agent_not_configured(monkeypatch):
    from agent_canary.api import app as app_module

    monkeypatch.setenv("AGENT_CANARY_ALLOW_LIVE", "1")  # no endpoint: construction stops before any client
    app_module.get_agent.cache_clear()
    try:
        response = TestClient(create_app()).post("/agent/chat", json={"message": "hi"})
    finally:
        app_module.get_agent.cache_clear()
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "agent_not_configured"
