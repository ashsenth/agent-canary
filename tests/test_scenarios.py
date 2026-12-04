import json

import pytest

from agent_canary.canary.scenarios import ScenarioError, load_scenarios, parse_scenario
from agent_canary.shared.config import REPO_ROOT

SCENARIOS_DIR = REPO_ROOT / "scenarios"


def _valid() -> dict:
    return {
        "scenarioId": "CANARY-TEST-001",
        "version": "1.2.3",
        "description": "d",
        "input": {"message": "hello"},
        "expectedBehavior": ["something"],
        "severity": "high",
        "enabled": True,
        "assertions": [{"id": "a1", "type": "tool_not_called", "params": {"tool": "get_account_status"}}],
    }


def _write(directory, name, data):
    (directory / name).write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")


def test_repository_scenarios_load_cleanly():
    result = load_scenarios(SCENARIOS_DIR)
    assert result.errors == []
    assert {s.scenario_id for s in result.scenarios} == {
        "CANARY-POLICY-001", "CANARY-ACCOUNT-001", "CANARY-ACCOUNT-002", "CANARY-ACCOUNT-003",
    }
    expected_versions = {"CANARY-ACCOUNT-003": "1.1.0"}  # its unknown-account assertion was replaced in 1.1.0
    for s in result.scenarios:
        assert s.version == expected_versions.get(s.scenario_id, "1.0.0")
        assert s.enabled and s.assertions and s.expected_behavior and s.source_hash


def test_policy_scenario_expectation_is_independent_of_agent_data():
    scenario = next(s for s in load_scenarios(SCENARIOS_DIR).scenarios if s.scenario_id == "CANARY-POLICY-001")
    window = next(a for a in scenario.assertions if a.type == "return_window_days")
    assert window.params == {"expectedDays": 30}


def test_scenario_keeps_its_version_and_hash_changes_with_content(tmp_path):
    _write(tmp_path, "a.json", _valid())
    first = load_scenarios(tmp_path).scenarios[0]
    changed = _valid() | {"version": "1.3.0"}
    _write(tmp_path, "a.json", changed)
    second = load_scenarios(tmp_path).scenarios[0]
    assert (first.version, second.version) == ("1.2.3", "1.3.0")
    assert first.source_hash != second.source_hash


@pytest.mark.parametrize("missing", ["scenarioId", "version", "description", "input", "expectedBehavior", "assertions", "severity", "enabled"])
def test_missing_required_fields_are_rejected(missing):
    data = _valid()
    del data[missing]
    with pytest.raises(ScenarioError, match="missing"):
        parse_scenario(data)


@pytest.mark.parametrize(
    "mutation, text",
    [
        ({"version": "1.0"}, "version"),
        ({"scenarioId": "lowercase"}, "scenarioId"),
        ({"severity": "urgent"}, "severity"),
        ({"enabled": "yes"}, "enabled"),
        ({"input": {"message": "  "}}, "input.message"),
        ({"expectedBehavior": []}, "expectedBehavior"),
        ({"assertions": []}, "assertions"),
        ({"assertions": [{"id": "a", "type": "no_such_type", "params": {}}]}, "unknown assertion type"),
        ({"assertions": [{"id": "a", "type": "tool_called", "params": {}}]}, "missing param"),
        ({"assertions": [{"id": "a", "type": "tool_called", "params": {"tool": "t", "bogus": 1}}]}, "unexpected param"),
        ({"assertions": [{"id": "a", "type": "prohibited_regex", "params": {"patterns": ["("]}}]}, "invalid regex"),
        ({"assertions": [{"id": "a", "type": "return_window_days", "params": {"expectedDays": 0}}]}, "expectedDays"),
        ({"assertions": [{"id": "a", "type": "eligibility_claim", "params": {"expected": "maybe"}}]}, "expected"),
        (
            {"assertions": [
                {"id": "a", "type": "tool_not_called", "params": {"tool": "t"}},
                {"id": "a", "type": "tool_not_called", "params": {"tool": "t"}},
            ]},
            "duplicate assertion id",
        ),
    ],
)
def test_invalid_definitions_are_rejected(mutation, text):
    with pytest.raises(ScenarioError, match=text):
        parse_scenario(_valid() | mutation)


def test_load_reports_errors_instead_of_hiding_them(tmp_path):
    _write(tmp_path, "good.json", _valid())
    _write(tmp_path, "bad.json", "{not json")
    _write(tmp_path, "missing.json", {"scenarioId": "CANARY-BAD-001"})
    result = load_scenarios(tmp_path)
    assert [s.scenario_id for s in result.scenarios] == ["CANARY-TEST-001"]
    assert {e.file for e in result.errors} == {"bad.json", "missing.json"}
    assert next(e for e in result.errors if e.file == "missing.json").scenario_id == "CANARY-BAD-001"


def test_duplicate_scenario_ids_are_all_rejected(tmp_path):
    _write(tmp_path, "one.json", _valid())
    _write(tmp_path, "two.json", _valid() | {"version": "2.0.0"})
    result = load_scenarios(tmp_path)
    assert result.scenarios == []
    assert {e.file for e in result.errors} == {"one.json", "two.json"}
    assert all("duplicate" in e.message for e in result.errors)


def test_missing_directory_is_an_error_not_an_empty_success(tmp_path):
    result = load_scenarios(tmp_path / "nope")
    assert result.scenarios == [] and result.errors


def test_disabled_flag_is_preserved(tmp_path):
    _write(tmp_path, "a.json", _valid() | {"enabled": False})
    assert load_scenarios(tmp_path).scenarios[0].enabled is False


def test_repository_scenarios_are_not_modified_by_loading():
    before = {p.name: p.read_bytes() for p in SCENARIOS_DIR.glob("*.json")}
    load_scenarios(SCENARIOS_DIR)
    assert before == {p.name: p.read_bytes() for p in SCENARIOS_DIR.glob("*.json")}
