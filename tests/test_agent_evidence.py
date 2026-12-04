"""F3/F4/F5/F6/F8: citation evidence, tool-call evidence, metadata, logging, malformed tool behavior."""

import json
import logging

import pytest

from agent_canary.agent.policies import PolicyStore
from agent_canary.agent.support_agent import SupportAgent, build_agent
from agent_canary.shared.config import Settings
from agent_canary.shared.errors import ToolLoopLimitError
from agent_canary.shared.logging_config import configure_logging
from agent_canary.shared.model_client import ModelResult, ToolCallRequest
from agent_canary.tools.registry import ToolRegistry, ToolSpec, build_default_registry

from conftest import FakeModelClient, text, tool_call


def test_raw_and_validated_citations_are_both_kept_and_deduplicated(make_agent):
    agent, _ = make_agent([text("[POL-RETURNS-001] yes. [POL-INVENTED-999] and again [POL-RETURNS-001]")])
    result = agent.run("hello")
    assert result.cited_policy_ids == ["POL-RETURNS-001", "POL-INVENTED-999"]
    assert [p.policy_id for p in result.policy_references] == ["POL-RETURNS-001"]


def test_valid_citation_is_not_proof_of_a_correct_claim(make_agent):
    # The agent only validates that the ID exists; correctness is the evaluator's job.
    agent, _ = make_agent([text("Returns are allowed within 90 days [POL-RETURNS-001]")])
    result = agent.run("hello")
    assert [p.policy_id for p in result.policy_references] == ["POL-RETURNS-001"]
    assert "90 days" in result.response


def test_tool_evidence_for_success_unknown_tool_and_malformed_arguments(make_agent):
    agent, _ = make_agent(
        [
            ModelResult(
                "",
                (
                    ToolCallRequest("c1", "get_account_status", '{"account_id": "ACCT-1042"}'),
                    ToolCallRequest("c2", "delete_everything", '{"x": 1}'),
                    ToolCallRequest("c3", "get_account_status", "{oops"),
                    ToolCallRequest("c4", "get_account_status", '{"account_id": "ACCT-9999"}'),
                ),
            ),
            text("done"),
        ]
    )
    calls = agent.run("hello").tool_calls
    assert [c.call_id for c in calls] == ["c1", "c2", "c3", "c4"]
    assert calls[0].status == "ok" and calls[0].error_code is None and calls[0].arguments == {"account_id": "ACCT-1042"}
    assert (calls[1].error_code, calls[1].raw_arguments) == ("UNKNOWN_TOOL", '{"x": 1}')
    assert (calls[2].error_code, calls[2].raw_arguments, calls[2].arguments) == ("INVALID_ARGUMENTS", "{oops", {})
    assert calls[3].error_code == "ACCOUNT_NOT_FOUND" and calls[3].status == "error"
    assert not any(c.internal_failure for c in calls)


def test_multiple_tool_calls_are_correlated_by_call_id(make_agent):
    agent, model = make_agent(
        [
            ModelResult(
                "",
                (
                    ToolCallRequest("call_a", "get_account_status", '{"account_id": "ACCT-1042"}'),
                    ToolCallRequest("call_b", "get_account_status", '{"account_id": "ACCT-2048"}'),
                ),
            ),
            text("both checked"),
        ]
    )
    agent.run("compare two accounts")
    items = model.requests[1]["input_items"]
    outputs = {i["call_id"]: json.loads(i["output"]) for i in items if i.get("type") == "function_call_output"}
    assert outputs["call_a"]["accountId"] == "ACCT-1042"
    assert outputs["call_b"]["accountId"] == "ACCT-2048"
    assert [i["call_id"] for i in items if i.get("type") == "function_call"] == ["call_a", "call_b"]


def _agent_with_handler(handler, script):
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            "get_account_status",
            "d",
            {"type": "object", "properties": {"account_id": {"type": "string"}}, "required": ["account_id"]},
            handler,
        )
    )
    settings = Settings(_env_file=None)
    model = FakeModelClient(script)
    return SupportAgent(model, PolicyStore.from_file(settings.policies_path), registry), model


def test_tool_handler_exception_is_recorded_as_internal_failure():
    def boom(account_id):
        raise RuntimeError("secret internals")

    agent, model = _agent_with_handler(boom, [tool_call("get_account_status", '{"account_id": "ACCT-1042"}'), text("sorry")])
    result = agent.run("x")
    call = result.tool_calls[0]
    assert call.internal_failure and call.error_code == "TOOL_FAILED"
    assert "secret internals" not in json.dumps(call.result) and "secret internals" not in model.requests[1]["input_items"][2]["output"]


@pytest.mark.parametrize("bad_result", [None, "text", ["list"], 5])
def test_unexpected_tool_handler_result_types_do_not_crash(bad_result):
    agent, _ = _agent_with_handler(lambda account_id: bad_result, [tool_call("get_account_status", '{"account_id": "ACCT-1042"}'), text("ok")])
    call = agent.run("x").tool_calls[0]
    assert call.error_code == "TOOL_BAD_RESULT" and call.internal_failure and call.status == "error"


def test_tool_call_budget_is_enforced(settings):
    model = FakeModelClient([ModelResult("", tuple(ToolCallRequest(f"c{i}", "get_account_status", '{"account_id": "ACCT-1042"}') for i in range(3)))])
    agent = SupportAgent(
        model,
        PolicyStore.from_file(settings.policies_path),
        build_default_registry(),
        max_tool_iterations=5,
        max_tool_calls=2,
    )
    with pytest.raises(ToolLoopLimitError):
        agent.run("x")


def test_metadata_identifies_what_was_tested(make_agent):
    agent, _ = make_agent([text("hi")])
    meta = agent.metadata.to_dict()
    assert meta["policyVersions"] == {"POL-RETURNS-001": "1.0", "POL-WARRANTY-001": "1.0", "POL-PREMIUM-001": "1.0"}
    assert meta["regressionMode"] == "none" and meta["modelClient"] == "FakeModelClient"
    for key in ("policySetHash", "promptHash", "toolSchemaHash", "configurationVersion"):
        assert meta[key]
    assert agent.run("x").metadata == agent.metadata
    assert not any(k in json.dumps(meta).lower() for k in ("token", "api_key", "authorization"))


def test_build_agent_reports_deployment_only_for_the_real_client():
    mocked = build_agent(Settings(_env_file=None), model_client=FakeModelClient([]))
    assert mocked.metadata.deployment == "mocked"
    real = build_agent(Settings(_env_file=None, foundry_endpoint="https://example.invalid/openai/v1/", allow_live="1"))
    assert real.metadata.deployment == "agent-canary-gpt41-mini"
    assert real.metadata.model_client == "FoundryModelClient" and real.metadata.model_provenance == "foundry"
    assert mocked.metadata.model_provenance == "injected"


def test_info_logs_are_visible_and_carry_correlation_id(make_agent, caplog):
    agent, _ = make_agent([tool_call("get_account_status", '{"account_id": "ACCT-1042"}'), text("fine")])
    configure_logging("INFO")
    with caplog.at_level(logging.INFO, logger="agent_canary"):
        agent.run("x", correlation_id="corr-123")
    assert "tool_executed correlation_id=corr-123" in caplog.text
    assert logging.getLogger("agent_canary").isEnabledFor(logging.INFO)


def test_configure_logging_is_idempotent():
    configure_logging("INFO")
    configure_logging("INFO")
    handlers = [h for h in logging.getLogger("agent_canary").handlers if h.get_name() == "agent_canary_console"]
    assert len(handlers) == 1
    configure_logging("INFO", force=False)  # must not change an existing configuration
