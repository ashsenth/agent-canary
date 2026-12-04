"""GET /canary/status, preserved endpoints, and the CLI (offline only)."""

import json

import pytest
from fastapi.testclient import TestClient

from agent_canary.api.app import agent_provider, create_app, results_store_provider
from agent_canary.canary.__main__ import main
from agent_canary.canary.offline import build_offline_runner
from agent_canary.canary.results import ResultStore

from conftest import text


@pytest.fixture
def api(tmp_path, make_agent):
    agent, _ = make_agent([text("Yes. [POL-RETURNS-001]")])
    app = create_app()
    store = ResultStore(tmp_path)
    app.dependency_overrides[results_store_provider] = lambda: store
    app.dependency_overrides[agent_provider] = lambda: (lambda: agent)
    return TestClient(app), store


def test_status_is_unknown_when_no_run_exists(api):
    client, _ = api
    body = client.get("/canary/status").json()
    assert body["behavioralHealth"] == "UNKNOWN" and body["latestRunId"] is None
    assert body["apiResponding"] is True and body["operationalHealth"] == "UNKNOWN"  # no run, so nothing is claimed
    assert "No full canary run" in body["note"]


def test_health_does_not_imply_behavioral_health(api):
    client, _ = api
    assert client.get("/health").json()["status"] == "healthy"
    assert client.get("/canary/status").json()["behavioralHealth"] != "HEALTHY"


def test_status_after_a_passing_run(api):
    client, store = api
    run = build_offline_runner("none", store).run()
    body = client.get("/canary/status").json()
    assert body["behavioralHealth"] == "HEALTHY" and body["latestRunId"] == run.summary["runId"]
    assert body["passedScenarios"] and body["failedScenarios"] == [] and body["failureClassifications"] == {}
    assert body["evidenceSource"] == "MOCKED" and body["regressionMode"] == "none"
    assert body["lastExecutionUtc"] and body["lastRunOperationalHealth"] == "HEALTHY"


def test_status_after_a_failing_run_and_after_recovery(api):
    client, store = api
    build_offline_runner("grounding", store).run()
    degraded = client.get("/canary/status").json()
    assert degraded["behavioralHealth"] == "DEGRADED" and degraded["operationalHealth"] == "HEALTHY"
    assert degraded["lastRunOperationalHealth"] == "HEALTHY"
    assert degraded["failedScenarios"][0]["scenarioId"] == "CANARY-POLICY-001"
    assert degraded["failedScenarios"][0]["failedAssertions"] == ["return-window-30-days"]
    assert degraded["failureClassifications"] == {"BEHAVIORAL_REGRESSION": 1}
    assert degraded["regressionMode"] == "grounding"
    assert client.get("/health").status_code == 200  # still operationally healthy

    build_offline_runner("none", store).run()
    assert client.get("/canary/status").json()["behavioralHealth"] == "HEALTHY"


def test_status_reports_unknown_when_results_are_corrupt(api):
    client, store = api
    (store.root).mkdir(parents=True, exist_ok=True)
    (store.root / "latest.json").write_text("{broken", encoding="utf-8")
    body = client.get("/canary/status").json()
    assert body["behavioralHealth"] == "UNKNOWN" and "could not be read" in body["note"]


def test_status_with_execution_failures_is_not_healthy(api):
    from agent_canary.shared.errors import ModelUnavailableError
    from conftest import FakeModelClient

    client, store = api
    build_offline_runner("none", store, model_client=FakeModelClient([ModelUnavailableError("down")] * 4)).run()
    body = client.get("/canary/status").json()
    assert body["behavioralHealth"] == "UNKNOWN" and body["lastRunOperationalHealth"] == "DEGRADED"
    assert body["failureClassifications"] == {"MODEL_EXECUTION_FAILURE": 4}


def test_chat_contract_is_extended_without_breaking_existing_fields(api):
    client, _ = api
    body = client.post("/agent/chat", json={"message": "hi", "correlationId": "c-1", "scenarioId": "CANARY-X-001"}).json()
    assert body["correlationId"] == "c-1" and body["response"] and body["toolCalls"] == []
    assert body["policyReferences"] == [{"policyId": "POL-RETURNS-001", "title": "Defective device returns", "version": "1.0"}]
    assert body["citedPolicyIds"] == ["POL-RETURNS-001"]
    assert body["metadata"]["regressionMode"] == "none" and body["metadata"]["policyVersions"]["POL-RETURNS-001"] == "1.0"


def test_chat_rejects_unsafe_scenario_id(api):
    client, _ = api
    assert client.post("/agent/chat", json={"message": "hi", "scenarioId": "bad id\n"}).status_code == 422


def test_chat_exposes_raw_tool_evidence(make_agent):
    from conftest import tool_call

    agent, _ = make_agent([tool_call("get_account_status", '{"account_id": "ACCT-9999"}', "call_77"), text("could not verify")])
    app = create_app()
    app.dependency_overrides[agent_provider] = lambda: (lambda: agent)
    call = TestClient(app).post("/agent/chat", json={"message": "Check ACCT-9999"}).json()["toolCalls"][0]
    assert (call["callId"], call["rawArguments"], call["errorCode"], call["status"]) == ("call_77", '{"account_id": "ACCT-9999"}', "ACCOUNT_NOT_FOUND", "error")


# ---- CLI (offline) -----------------------------------------------------------------

def test_cli_run_healthy_and_regressed_exit_codes(tmp_path, capsys):
    assert main(["run", "--results-dir", str(tmp_path)]) == 0
    assert main(["run", "--mode", "grounding", "--results-dir", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "[MOCKED]" in out and "RETURN_WINDOW_MISMATCH" in out
    assert ResultStore(tmp_path).load_latest_summary()["regressionMode"] == "grounding"


def test_cli_no_save_writes_nothing(tmp_path):
    assert main(["run", "--no-save", "--results-dir", str(tmp_path)]) == 0
    assert list(tmp_path.iterdir()) == []


def test_cli_live_requires_explicit_confirmation(capsys):
    assert main(["run", "--live"]) == 2
    assert "billable" in capsys.readouterr().err


def test_cli_live_rejects_mode_switching(capsys):
    assert main(["run", "--live", "--confirm-live", "--mode", "grounding"]) == 2


def test_cli_recovery_and_status(tmp_path, capsys):
    assert main(["status", "--results-dir", str(tmp_path)]) == 0
    assert "UNKNOWN" in capsys.readouterr().out
    assert main(["recovery", "--mode", "tool-output", "--results-dir", str(tmp_path)]) == 0
    assert "RECOVERED" in capsys.readouterr().out
    assert json.loads((next((tmp_path / "recoveries").glob("*.json"))).read_text(encoding="utf-8"))["outcome"] == "RECOVERED"


def test_cli_baseline(tmp_path, capsys):
    assert main(["baseline", "--results-dir", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["repetitions"] == 3
