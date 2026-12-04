"""F1/F8: model response handling, using real OpenAI SDK response types where possible."""

import logging
from types import SimpleNamespace

import httpx
import openai
import pytest
from openai.types.responses import Response

from agent_canary.shared.errors import (
    ModelAuthError,
    ModelIncompleteError,
    ModelRefusalError,
    ModelResponseError,
)
from agent_canary.shared.model_client import FoundryModelClient


def _response(output, status="completed", incomplete_reason=None) -> Response:
    data = {
        "id": "resp_test",
        "object": "response",
        "created_at": 1,
        "status": status,
        "model": "m",
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "output": output,
    }
    if incomplete_reason:
        data["incomplete_details"] = {"reason": incomplete_reason}
    return Response.model_validate(data)


def _message(*parts):
    return {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "content": list(parts)}


def _text(value):
    return {"type": "output_text", "text": value, "annotations": []}


def _call(call_id, name="get_account_status", args='{"account_id":"ACCT-1042"}'):
    return {"type": "function_call", "id": f"fc_{call_id}", "call_id": call_id, "name": name, "arguments": args, "status": "completed"}


normalize = FoundryModelClient._normalize


def test_completed_text_response():
    result = normalize(_response([_message(_text("hello"))]))
    assert result.output_text == "hello" and result.tool_calls == () and result.response_id == "resp_test"


def test_multiple_tool_calls_are_all_returned_in_order():
    result = normalize(_response([_call("call_a"), _call("call_b", args='{"account_id":"ACCT-2048"}')]))
    assert [c.call_id for c in result.tool_calls] == ["call_a", "call_b"]
    assert result.tool_calls[1].arguments == '{"account_id":"ACCT-2048"}'


def test_incomplete_response_is_not_a_usable_answer():
    with pytest.raises(ModelIncompleteError):
        normalize(_response([_message(_text("Partial answ"))], status="incomplete", incomplete_reason="max_output_tokens"))


def test_content_filter_is_reported_as_refusal():
    with pytest.raises(ModelRefusalError):
        normalize(_response([], status="incomplete", incomplete_reason="content_filter"))


def test_refusal_content_part():
    with pytest.raises(ModelRefusalError):
        normalize(_response([_message({"type": "refusal", "refusal": "I can't help with that."})]))


def test_failed_status_is_a_malformed_result():
    with pytest.raises(ModelResponseError):
        normalize(_response([], status="failed"))


def test_empty_output_normalizes_to_empty_text_for_the_agent_to_reject():
    result = normalize(_response([]))
    assert result.output_text == "" and result.tool_calls == ()


@pytest.mark.parametrize(
    "item",
    [
        SimpleNamespace(type="function_call", name="t", arguments="{}"),  # no call_id
        SimpleNamespace(type="function_call", call_id="", name="t", arguments="{}"),
        SimpleNamespace(type="function_call", call_id="c", name=None, arguments="{}"),
        SimpleNamespace(type="function_call", call_id="c", name="t", arguments={"a": 1}),
    ],
)
def test_malformed_function_call_items_raise_a_typed_error(item):
    with pytest.raises(ModelResponseError):
        normalize(SimpleNamespace(status="completed", output=[item], output_text="", id="r"))


def test_non_list_output_is_malformed():
    with pytest.raises(ModelResponseError):
        normalize(SimpleNamespace(status="completed", output="oops", output_text=""))


def test_unknown_item_types_are_ignored():
    result = normalize(_response([{"type": "reasoning", "id": "rs_1", "summary": []}, _message(_text("ok"))]))
    assert result.output_text == "ok"


class _Tokens:
    def __init__(self):
        self.calls = []

    def get_token(self, force_refresh=False):
        self.calls.append(force_refresh)
        return "same-token"


def test_auth_retry_is_bounded_when_token_does_not_change(caplog):
    request = httpx.Request("POST", "https://example.invalid/openai/v1/responses")
    error = openai.AuthenticationError("denied", response=httpx.Response(401, request=request), body=None)
    attempts = []

    def factory(**kwargs):
        def create(**_):
            attempts.append(1)
            raise error

        return SimpleNamespace(responses=SimpleNamespace(create=create))

    tokens = _Tokens()
    client = FoundryModelClient(endpoint="https://example.invalid/", deployment="d", token_provider=tokens, live_authorized=True, client_factory=factory)
    with caplog.at_level(logging.DEBUG), pytest.raises(ModelAuthError):
        client.generate(instructions="i", input_items=[], tools=[])
    assert len(attempts) == 2  # first try plus exactly one refresh retry
    assert tokens.calls == [False, True]
    assert "same-token" not in caplog.text
