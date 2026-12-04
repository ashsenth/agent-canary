import json

import pytest

from agent_canary.agent.policies import PolicyStore, load_policies
from agent_canary.shared.errors import DataError, PolicyNotFoundError


def test_loads_expected_policies(settings):
    policies = load_policies(settings.policies_path)
    assert [p.policy_id for p in policies] == [
        "POL-RETURNS-001",
        "POL-WARRANTY-001",
        "POL-PREMIUM-001",
    ]
    for p in policies:
        assert p.title and p.version and p.content


def test_get_missing_policy_raises(settings):
    store = PolicyStore.from_file(settings.policies_path)
    assert store.get("POL-RETURNS-001").title == "Defective device returns"
    with pytest.raises(PolicyNotFoundError):
        store.get("POL-DOES-NOT-EXIST")


def test_missing_file_raises(tmp_path):
    with pytest.raises(DataError):
        load_policies(tmp_path / "nope.json")


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        "[]",
        json.dumps({"policies": []}),
        json.dumps({"policies": [{"policyId": "P1", "title": "t", "version": "1"}]}),
        json.dumps({"policies": [{"policyId": "P1", "title": "t", "version": "1", "content": "  "}]}),
        json.dumps(
            {
                "policies": [
                    {"policyId": "P1", "title": "t", "version": "1", "content": "c"},
                    {"policyId": "P1", "title": "t", "version": "1", "content": "c"},
                ]
            }
        ),
    ],
)
def test_invalid_policy_data_raises(tmp_json, content):
    with pytest.raises(DataError):
        load_policies(tmp_json(content))


def test_every_policy_is_supplied_to_the_model(make_agent):
    # F2: retrieval was replaced by supplying all three policies on every request.
    from conftest import text

    agent, model = make_agent([text("I cannot answer that.")])
    agent.run("hello there")
    instructions = model.requests[0]["instructions"]
    for policy_id in ("POL-RETURNS-001", "POL-WARRANTY-001", "POL-PREMIUM-001"):
        assert policy_id in instructions
    assert "(version 1.0)" in instructions
