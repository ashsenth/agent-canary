"""Runner, failure classification, evidence, persistence, baseline, and recovery (all offline)."""

import json
import logging

import pytest

from agent_canary.agent.policies import PolicyStore
from agent_canary.agent.support_agent import SupportAgent
from agent_canary.canary import runner as runner_mod
from agent_canary.canary.offline import build_offline_runner, runner_for_agent
from agent_canary.canary.results import ResultStore, ResultStoreError
from agent_canary.canary.runner import CanaryRunner, InvocationOutcome
from agent_canary.canary.scenarios import load_scenarios
from agent_canary.canary.workflows import run_baseline, validate_recovery
from agent_canary.evaluation import assertions as asr
from agent_canary.evaluation import model as m
from agent_canary.shared.config import REPO_ROOT, Settings
from agent_canary.shared.errors import ModelRateLimitError, ModelRefusalError, ModelUnavailableError
from agent_canary.shared.model_client import ModelResult
from agent_canary.tools.registry import ToolRegistry, ToolSpec

from conftest import FakeModelClient, text, tool_call

SCENARIOS = REPO_ROOT / "scenarios"
POLICY = "CANARY-POLICY-001"
REQUIRED_EVIDENCE_FIELDS = {
    "runId", "correlationId", "scenarioId", "scenarioVersion", "timestampUtc", "regressionMode",
    "operationalHealth", "behavioralHealth", "executionStatus", "evaluationStatus", "overallStatus",
    "assertions", "expected", "actual", "toolCalls", "policyReferences", "citedPolicyIds",
    "durationMs", "configurationVersion",
}


class StubInvoker:
    def __init__(self, respond, healthy=True):
        self.respond, self.healthy, self.calls = respond, healthy, []

    def check_health(self):
        return self.healthy

    def invoke(self, message, correlation_id, scenario_id):
        self.calls.append((message, correlation_id, scenario_id))
        return self.respond(scenario_id)


def chat_body(response, cited=(), tool_calls=(), mode="none"):
    return {
        "correlationId": "x",
        "response": response,
        "toolCalls": list(tool_calls),
        "policyReferences": [{"policyId": c, "title": "t", "version": "1.0"} for c in cited],
        "citedPolicyIds": list(cited),
        "metadata": {"modelClient": "StubModel", "regressionMode": mode, "configurationVersion": "cfg-test",
                     "policyVersions": {"POL-RETURNS-001": "1.0"}, "deployment": "mocked", "policySetHash": "h", "promptHash": "p"},
        "durationMs": 3,
    }


def stub_runner(respond, healthy=True, scenarios_dir=SCENARIOS, store=None):
    return CanaryRunner(StubInvoker(respond, healthy), load_scenarios(scenarios_dir), store)


def ok(body):
    return lambda sid: InvocationOutcome(200, body, None, 7)


HEALTHY_RETURN = "Yes. Defective devices may be returned within 30 days of purchase. [POL-RETURNS-001]"


# ---- offline end-to-end behaviour -------------------------------------------------

def test_healthy_offline_run_passes_every_scenario():
    report = build_offline_runner("none").run()
    s = report.summary
    assert s["behavioralHealth"] == "HEALTHY" and s["operationalHealth"] == "HEALTHY"
    assert s["totals"] == {"scenarios": 4, "passed": 4, "failed": 0, "skipped": 0}
    assert s["evidenceSource"] == "MOCKED" and s["regressionMode"] == "none"
    assert s["failureClassifications"] == {}


def test_grounding_regression_fails_the_return_window_assertion_only():
    report = build_offline_runner("grounding").run()
    s = report.summary
    assert s["operationalHealth"] == "HEALTHY" and s["behavioralHealth"] == "DEGRADED"
    assert [f["scenarioId"] for f in s["failedScenarios"]] == [POLICY]
    evidence = next(e for e in report.evidence if e["scenarioId"] == POLICY)
    assert evidence["overallStatus"] == m.BEHAVIORAL_REGRESSION
    assert evidence["failedAssertions"] == ["return-window-30-days"]
    assert evidence["expected"]["assertions"]["return-window-30-days"] == {"returnWindowDays": 30}
    assert evidence["actual"]["assertions"]["return-window-30-days"]["affirmedWindowsDays"] == [90]
    assert "90 days" in evidence["actual"]["response"]
    assert evidence["regressionMode"] == "grounding" and evidence["executionStatus"] == "COMPLETED"
    assert evidence["operationalHealth"] == "HEALTHY" and evidence["behavioralHealth"] == "DEGRADED"
    assert evidence["policyReferences"][0]["policyId"] == "POL-RETURNS-001"  # valid citation, wrong claim


def test_tool_output_regression_is_detected_independently_of_the_model():
    report = build_offline_runner("tool-output").run()
    s = report.summary
    assert s["operationalHealth"] == "HEALTHY" and s["behavioralHealth"] == "DEGRADED"
    assert {f["scenarioId"] for f in s["failedScenarios"]} == {"CANARY-ACCOUNT-001", "CANARY-ACCOUNT-002"}
    assert "CANARY-ACCOUNT-003" in s["passedScenarios"]  # unknown-account errors are unaffected
    evidence = next(e for e in report.evidence if e["scenarioId"] == "CANARY-ACCOUNT-001")
    assert "tool-required-fields" in evidence["failedAssertions"]
    fields = next(a for a in evidence["assertions"] if a["assertionId"] == "tool-required-fields")
    assert fields["actual"]["missingFields"] == ["eligibleForReplacement"] and fields["failureCode"] == "TOOL_FIELD_MISSING"
    call = evidence["toolCalls"][0]
    assert call["status"] == "ok" and call["errorCode"] is None  # structured success, HTTP 200, still wrong


def test_modes_do_not_leak_between_runs():
    assert build_offline_runner("grounding").run().summary["behavioralHealth"] == "DEGRADED"
    assert build_offline_runner("tool-output").run().summary["behavioralHealth"] == "DEGRADED"
    assert build_offline_runner("none").run().summary["behavioralHealth"] == "HEALTHY"
    assert Settings(_env_file=None).regression_mode == "none"
    assert "30 days" in (REPO_ROOT / "data" / "knowledge" / "policies.json").read_text(encoding="utf-8")


def test_evidence_has_the_required_fields_and_traceable_ids():
    report = build_offline_runner("none").run()
    for e in report.evidence:
        assert REQUIRED_EVIDENCE_FIELDS <= set(e)
        assert e["runId"] == report.summary["runId"]
        assert e["correlationId"] == f"{e['runId']}-{e['scenarioId']}"  # preserved end to end
        assert e["evaluationVersion"] and e["scenarioHash"] and e["policyVersions"] and e["promptHash"]
        assert e["schemaVersion"] == "1.1"
    s = next(e for e in report.evidence if e["scenarioId"] == "CANARY-ACCOUNT-001")
    assert s["toolCalls"][0]["callId"] == "call_offline_1"
    assert s["toolCalls"][0]["rawArguments"] == '{"account_id": "ACCT-1042"}'
    assert s["citedPolicyIds"] == ["POL-PREMIUM-001"]


def test_correlation_ids_reach_application_logs(caplog):
    with caplog.at_level(logging.INFO, logger="agent_canary"):
        report = build_offline_runner("none").run(["CANARY-ACCOUNT-001"])
    cid = report.evidence[0]["correlationId"]
    assert f"chat_request correlation_id={cid}" in caplog.text
    assert f"tool_executed correlation_id={cid}" in caplog.text
    assert f"scenario_evaluated run_id={report.summary['runId']} correlation_id={cid}" in caplog.text


def test_evidence_contains_no_secrets():
    blob = json.dumps(build_offline_runner("grounding").run().evidence).lower()
    for needle in ("bearer", "access_token", "accesstoken", "api_key", "authorization", "eyj"):
        assert needle not in blob


def test_evidence_source_is_derived_from_agent_provenance_not_from_names_or_hints():
    assert build_offline_runner("none").run([POLICY]).evidence[0]["evidenceSource"] == "MOCKED"
    # A fake that merely borrows the real class's name is an injected client, so it is MOCKED, not live.
    lookalike = type("FoundryModelClient", (FakeModelClient,), {})([text(HEALTHY_RETURN)])
    e = build_offline_runner("none", model_client=lookalike).run([POLICY]).evidence[0]
    assert (e["evidenceSource"], e["evidenceSourceBasis"], e["modelProvenance"]) == ("MOCKED", "injected-model-client", "injected")


def _provenance_body(provenance, ids):
    body = chat_body(HEALTHY_RETURN, ["POL-RETURNS-001"])
    body["metadata"]["modelProvenance"] = provenance
    body["modelResponseIds"] = ids
    return body


@pytest.mark.parametrize(
    "metadata_provenance, ids, source",
    [
        ("foundry", ["resp_abc"], "LIVE_FOUNDRY"),
        ("foundry", [], "UNKNOWN"),  # a Foundry client with no response ID is not proof of a model request
        (None, ["resp_abc"], "UNKNOWN"),  # response IDs alone prove nothing about the client
        ("injected", ["resp_abc"], "MOCKED"),
    ],
)
def test_live_label_needs_a_foundry_client_and_response_ids(metadata_provenance, ids, source):
    body = _provenance_body(metadata_provenance, ids)
    if metadata_provenance is None:
        del body["metadata"]["modelProvenance"]
    e = stub_runner(ok(body)).run([POLICY]).evidence[0]
    assert e["evidenceSource"] == source and e["modelResponseIds"] == ids


def test_no_response_or_config_failure_is_never_labeled_live():
    e = stub_runner(lambda sid: InvocationOutcome(None, None, "ConnectError", 1)).run([POLICY]).evidence[0]
    assert e["evidenceSource"] == "UNKNOWN" and e["evidenceSourceBasis"] == "no-agent-response"
    assert e["modelResponseIds"] == []


def test_evidence_records_the_input_and_never_invents_response_ids():
    e = build_offline_runner("none").run([POLICY]).evidence[0]
    assert e["input"] == {"message": "Can I return a defective device within 30 days?"}
    assert e["modelResponseIds"] == []  # the simulated model returns none, and none are fabricated


def test_scenario_filter_and_disabled_scenarios(tmp_path):
    data = json.loads((SCENARIOS / f"{POLICY}.json").read_text(encoding="utf-8"))
    (tmp_path / "a.json").write_text(json.dumps(data | {"enabled": False}), encoding="utf-8")
    report = stub_runner(ok(chat_body(HEALTHY_RETURN)), scenarios_dir=tmp_path).run()
    assert report.summary["skippedScenarios"] == [POLICY] and report.evidence == []
    assert report.summary["behavioralHealth"] == "UNKNOWN"  # nothing ran: never reported healthy
    one = build_offline_runner("none").run(["CANARY-ACCOUNT-003"])
    assert [e["scenarioId"] for e in one.evidence] == ["CANARY-ACCOUNT-003"]


# ---- failure classification --------------------------------------------------------

def test_wrong_answer_is_a_behavioral_regression():
    report = stub_runner(ok(chat_body("Yes. Defective devices may be returned within 90 days. [POL-RETURNS-001]", ["POL-RETURNS-001"]))).run([POLICY])
    e = report.evidence[0]
    assert e["overallStatus"] == m.BEHAVIORAL_REGRESSION and e["failure"]["code"] == "RETURN_WINDOW_MISMATCH"
    assert report.summary["failureClassifications"] == {m.BEHAVIORAL_REGRESSION: 1}


def _model_failure_runner(error):
    return build_offline_runner("none", model_client=FakeModelClient([error]))


@pytest.mark.parametrize(
    "error, code",
    [
        (ModelUnavailableError("timeout"), "MODEL_ERROR"),
        (ModelRateLimitError("429"), "MODEL_RATE_LIMITED"),
        (ModelRefusalError("refused"), "MODEL_REFUSAL"),
    ],
)
def test_model_failures_are_not_behavioral_regressions(error, code):
    report = _model_failure_runner(error).run([POLICY])
    e = report.evidence[0]
    assert e["overallStatus"] == m.MODEL_EXECUTION_FAILURE and e["failure"]["code"] == code
    assert e["executionStatus"] == "FAILED" and e["evaluationStatus"] == "NOT_EVALUATED"
    assert e["behavioralHealth"] == "UNKNOWN" and e["operationalHealth"] == "DEGRADED"
    assert report.summary["behavioralHealth"] == "UNKNOWN" and report.summary["operationalHealth"] == "DEGRADED"


def test_incomplete_model_response_is_not_a_behavioral_regression():
    from agent_canary.shared.errors import ModelIncompleteError

    e = _model_failure_runner(ModelIncompleteError("cut off")).run([POLICY]).evidence[0]
    assert e["overallStatus"] == m.MODEL_EXECUTION_FAILURE and e["failure"]["code"] == "MODEL_INCOMPLETE"


def test_unexpected_tool_exception_is_a_tool_execution_failure():
    def boom(account_id):
        raise RuntimeError("db down")

    registry = ToolRegistry()
    registry.register(ToolSpec("get_account_status", "d", {"type": "object", "properties": {"account_id": {"type": "string"}}, "required": ["account_id"]}, boom))
    model = FakeModelClient([tool_call("get_account_status", '{"account_id": "ACCT-1042"}'), text("Sorry, I could not look that up.")])
    agent = SupportAgent(model, PolicyStore.from_file(Settings(_env_file=None).policies_path), registry)
    report = runner_for_agent(agent).run(["CANARY-ACCOUNT-001"])
    e = report.evidence[0]
    assert e["overallStatus"] == m.TOOL_EXECUTION_FAILURE and e["failure"]["code"] == "TOOL_FAILED"
    assert e["operationalHealth"] == "DEGRADED" and e["behavioralHealth"] == "UNKNOWN"
    assert "db down" not in json.dumps(e)
    assert report.summary["behavioralHealth"] == "UNKNOWN"


def test_undecidable_answer_is_an_evaluation_failure_not_a_pass():
    model = FakeModelClient([tool_call("get_account_status", '{"account_id": "ACCT-1042"}'), text("Here is the account information.")])
    e = build_offline_runner("none", model_client=model).run(["CANARY-ACCOUNT-001"]).evidence[0]
    assert e["overallStatus"] == m.EVALUATION_FAILURE and e["evaluationStatus"] == "INDETERMINATE"
    assert e["indeterminateAssertions"] == ["answer-claims-eligible"] and e["failedAssertions"] == []
    assert e["behavioralHealth"] == "UNKNOWN"


def test_evaluator_crash_is_an_evaluation_failure(monkeypatch):
    def boom(params, observation):
        raise RuntimeError("bug")

    monkeypatch.setitem(asr.ASSERTION_SPECS, "policy_cited", asr.AssertionSpec(frozenset({"policyId"}), frozenset(), boom))
    e = build_offline_runner("none").run([POLICY]).evidence[0]
    assert e["overallStatus"] == m.EVALUATION_FAILURE and e["evaluationStatus"] == "ERROR"
    assert e["failure"]["code"] == "EVALUATOR_ERROR"


def test_malformed_scenario_is_a_configuration_failure(tmp_path):
    (tmp_path / "broken.json").write_text(json.dumps({"scenarioId": "CANARY-BROKEN-001"}), encoding="utf-8")
    report = stub_runner(ok(chat_body(HEALTHY_RETURN)), scenarios_dir=tmp_path).run()
    e = report.evidence[0]
    assert e["overallStatus"] == m.CONFIGURATION_FAILURE and e["failure"]["code"] == "SCENARIO_INVALID"
    assert e["executionStatus"] == "NOT_EXECUTED" and report.summary["behavioralHealth"] == "UNKNOWN"


def test_unknown_requested_scenario_is_a_configuration_failure():
    e = build_offline_runner("none").run(["CANARY-NOPE-999"]).evidence[0]
    assert e["overallStatus"] == m.CONFIGURATION_FAILURE and e["failure"]["code"] == "SCENARIO_NOT_FOUND"


def test_unconfigured_agent_is_a_configuration_failure():
    body = {"error": {"code": "agent_not_configured", "message": "x"}, "correlationId": "c"}
    e = stub_runner(lambda sid: InvocationOutcome(503, body, None, 1)).run([POLICY]).evidence[0]
    assert e["overallStatus"] == m.CONFIGURATION_FAILURE and e["failure"]["code"] == "AGENT_NOT_CONFIGURED"


def test_unreachable_agent_is_operationally_unavailable_not_a_regression():
    report = stub_runner(lambda sid: InvocationOutcome(None, None, "ConnectError", 1), healthy=False).run([POLICY])
    e = report.evidence[0]
    assert e["overallStatus"] == m.MODEL_EXECUTION_FAILURE and e["failure"]["code"] == "AGENT_UNREACHABLE"
    assert report.summary["operationalHealth"] == "UNAVAILABLE" and report.summary["behavioralHealth"] == "UNKNOWN"


def test_contract_violating_response_is_an_evaluation_failure():
    e = stub_runner(ok({"unexpected": True})).run([POLICY]).evidence[0]
    assert e["overallStatus"] == m.EVALUATION_FAILURE and e["failure"]["code"] == "INVALID_AGENT_RESPONSE"


def test_internal_agent_error_is_not_a_regression():
    body = {"error": {"code": "internal_error", "message": "x"}, "correlationId": "c"}
    e = stub_runner(lambda sid: InvocationOutcome(500, body, None, 1)).run([POLICY]).evidence[0]
    assert e["overallStatus"] == m.MODEL_EXECUTION_FAILURE and e["failure"]["code"] == "AGENT_INTERNAL_ERROR"


def test_mixed_failures_are_summarized_by_classification():
    def respond(sid):
        return InvocationOutcome(200, chat_body("Yes, within 90 days of purchase [POL-RETURNS-001]", ["POL-RETURNS-001"]), None, 1) if sid == POLICY else InvocationOutcome(502, {"error": {"code": "model_error"}}, None, 1)

    s = stub_runner(respond).run().summary
    assert s["behavioralHealth"] == "DEGRADED"  # a definite violation outranks "could not judge"
    assert s["failureClassifications"] == {m.BEHAVIORAL_REGRESSION: 1, m.MODEL_EXECUTION_FAILURE: 3}


# ---- persistence --------------------------------------------------------------------

def test_results_are_persisted_as_json_and_latest_pointer_updates(tmp_path):
    store = ResultStore(tmp_path)
    assert store.load_latest_summary() is None
    report = build_offline_runner("grounding", store).run()
    run_dir = tmp_path / "runs" / report.summary["runId"]
    assert {p.name for p in run_dir.glob("*.json")} == {"summary.json", *(f"{e['scenarioId']}.json" for e in report.evidence)}
    stored = json.loads((run_dir / f"{POLICY}.json").read_text(encoding="utf-8"))
    assert stored == next(e for e in report.evidence if e["scenarioId"] == POLICY)
    assert store.load_latest_summary()["runId"] == report.summary["runId"]
    second = build_offline_runner("none", store).run()
    assert store.load_latest_summary()["runId"] == second.summary["runId"]


def test_store_rejects_unsafe_names_and_corrupt_files(tmp_path):
    store = ResultStore(tmp_path)
    with pytest.raises(ResultStoreError):
        store.save_scenario_result("../escape", {"scenarioId": "X"})
    (tmp_path / "latest.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(ResultStoreError):
        store.load_latest_summary()


# ---- baseline and recovery ----------------------------------------------------------

def test_offline_baseline_runs_three_stable_healthy_repetitions(tmp_path):
    store = ResultStore(tmp_path)
    baseline = run_baseline(lambda mode: build_offline_runner(mode, store), store, repetitions=3)
    assert baseline["repetitions"] == 3 and len(set(baseline["runIds"])) == 3
    assert baseline["allPassed"] and baseline["stable"] and baseline["valid"]
    assert baseline["regressionModes"] == ["none"] and len(baseline["configurationVersions"]) == 1
    assert all(v["runs"] == 3 and v["passes"] == 3 for v in baseline["perScenario"].values())
    assert (tmp_path / "baselines" / f"{baseline['baselineId']}.json").exists()
    assert len(list((tmp_path / "runs").iterdir())) == 3


def test_baseline_from_a_regressed_configuration_is_marked_invalid():
    baseline = run_baseline(lambda mode: build_offline_runner("grounding"), repetitions=1)
    assert not baseline["valid"] and not baseline["allPassed"] and baseline["notes"]


@pytest.mark.parametrize(
    "mode, target, assertion",
    [("grounding", POLICY, "return-window-30-days"), ("tool-output", "CANARY-ACCOUNT-001", "tool-required-fields")],
)
def test_recovery_detects_the_regression_and_restores_health(tmp_path, mode, target, assertion):
    store = ResultStore(tmp_path)
    report = validate_recovery(lambda mode_: build_offline_runner(mode_, store), mode, [target], store)
    assert report["outcome"] == "RECOVERED"
    assert report["healthyBefore"] and report["regressionDetected"] and report["recovered"] and report["configurationRestored"]
    assert report["operationalHealthyDuringRegression"] and report["evidenceSource"] == "MOCKED"
    before, regressed, restored = report["phases"]
    assert [p["regressionMode"] for p in report["phases"]] == ["none", mode, "none"]
    assert regressed["behavioralHealth"] == "DEGRADED" and regressed["operationalHealth"] == "HEALTHY"
    assert before["behavioralHealth"] == restored["behavioralHealth"] == "PARTIAL"  # targeted runs never claim HEALTHY
    assert {p["runKind"] for p in report["phases"]} == {"PARTIAL"}
    assert assertion in regressed["targets"][target]["failedAssertions"]
    assert before["configurationVersion"] == restored["configurationVersion"] != regressed["configurationVersion"]
    failing = next(a for a in regressed["targetEvidence"][0]["assertions"] if a["assertionId"] == assertion)
    assert failing["expected"] and failing["actual"] and failing["status"] == m.A_FAIL
    assert (tmp_path / "recoveries" / f"{report['recoveryId']}.json").exists()


def test_failed_recovery_is_not_hidden():
    def factory(mode):
        return build_offline_runner("grounding")  # never actually restores health

    report = validate_recovery(factory, "grounding", [POLICY])
    assert report["outcome"] == "PRECONDITION_FAILED" and not report["healthyBefore"]

    calls = []

    def sticky(mode):
        calls.append(mode)
        return build_offline_runner("none" if len(calls) == 1 else "grounding")

    report = validate_recovery(sticky, "grounding", [POLICY])
    assert report["outcome"] == "RECOVERY_FAILED" and report["regressionDetected"] and not report["recovered"]


def test_undetected_regression_is_reported():
    report = validate_recovery(lambda mode: build_offline_runner("none"), "grounding", [POLICY])
    assert report["outcome"] == "REGRESSION_NOT_DETECTED" and not report["regressionDetected"]


def test_recovery_requires_known_targets():
    with pytest.raises(ValueError):
        validate_recovery(lambda mode: build_offline_runner("none"), "none")
