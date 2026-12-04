import json

import pytest

from agent_canary.shared.errors import AgentLoopError, ModelRateLimitError, ModelUnavailableError

from conftest import text, tool_call


def test_policy_grounding_and_reference(make_agent):
    agent, model = make_agent([text("Yes, within 30 days of purchase. [POL-RETURNS-001]")])
    result = agent.run("Can I return a defective device within 30 days?")
    instructions = model.requests[0]["instructions"]
    assert "POL-RETURNS-001" in instructions and "30 days" in instructions
    assert [p.policy_id for p in result.policy_references] == ["POL-RETURNS-001"]
    assert result.tool_calls == []


def test_no_fabricated_policy_references(make_agent):
    agent, _ = make_agent([text("See [POL-INVENTED-999] and [POL-WARRANTY-001].")])
    result = agent.run("Can I return a defective device?")
    # All real policies are supplied now (F2); an invented ID is never a validated reference
    # but is preserved as raw evidence (F3).
    assert [p.policy_id for p in result.policy_references] == ["POL-WARRANTY-001"]
    assert result.cited_policy_ids == ["POL-INVENTED-999", "POL-WARRANTY-001"]


def test_no_references_when_none_cited(make_agent):
    agent, _ = make_agent([text("I cannot answer that from the available policies.")])
    assert agent.run("What is the weather?").policy_references == []


def test_genuine_tool_call_and_result_handling(make_agent):
    agent, model = make_agent(
        [
            tool_call("get_account_status", '{"account_id": "ACCT-1042"}'),
            text("ACCT-1042 is eligible for replacement. [POL-PREMIUM-001]"),
        ]
    )
    result = agent.run("Check the replacement eligibility for ACCT-1042.")
    assert len(result.tool_calls) == 1
    call = result.tool_calls[0]
    assert call.name == "get_account_status"
    assert call.arguments == {"account_id": "ACCT-1042"}
    assert call.result["eligibleForReplacement"] is True
    assert [p.policy_id for p in result.policy_references] == ["POL-PREMIUM-001"]

    second_input = model.requests[1]["input_items"]
    assert second_input[1]["type"] == "function_call"
    output = second_input[2]
    assert output["type"] == "function_call_output" and output["call_id"] == "call_1"
    assert json.loads(output["output"])["accountId"] == "ACCT-1042"
    assert model.requests[0]["tools"][0]["name"] == "get_account_status"


def test_unknown_account_result_is_passed_to_model(make_agent):
    agent, model = make_agent(
        [tool_call("get_account_status", '{"account_id": "ACCT-9999"}'), text("Account could not be verified.")]
    )
    result = agent.run("Check ACCT-9999")
    assert result.tool_calls[0].status == "error"
    assert "ACCOUNT_NOT_FOUND" in model.requests[1]["input_items"][2]["output"]


def test_unknown_tool_handled(make_agent):
    agent, _ = make_agent([tool_call("delete_everything", "{}"), text("Sorry, I cannot do that.")])
    result = agent.run("do it")
    assert result.tool_calls[0].result["error"]["code"] == "UNKNOWN_TOOL"
    assert result.response == "Sorry, I cannot do that."


def test_malformed_tool_arguments_handled(make_agent):
    agent, _ = make_agent([tool_call("get_account_status", "{oops"), text("I could not look that up.")])
    result = agent.run("Check ACCT-1042")
    assert result.tool_calls[0].result["error"]["code"] == "INVALID_ARGUMENTS"


def test_model_failure_propagates_typed_error(make_agent):
    agent, _ = make_agent([ModelUnavailableError("down")])
    with pytest.raises(ModelUnavailableError):
        agent.run("hello")


def test_iteration_limit(make_agent):
    agent, model = make_agent([tool_call("get_account_status", '{"account_id": "ACCT-1042"}')] * 3, max_iterations=3)
    with pytest.raises(AgentLoopError):
        agent.run("loop")
    assert len(model.requests) == 3


def test_empty_model_response_is_an_error(make_agent):
    agent, _ = make_agent([text("   ")])
    with pytest.raises(AgentLoopError):
        agent.run("hello")


def test_rate_limit_error_type(make_agent):
    agent, _ = make_agent([ModelRateLimitError("slow down")])
    with pytest.raises(ModelRateLimitError):
        agent.run("hello")
