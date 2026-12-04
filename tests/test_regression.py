"""Regression modes: explicit, reversible, isolated."""

import pytest

from agent_canary.agent.policies import PolicyStore
from agent_canary.agent.regression import (
    RegressionMode,
    apply_policy_regression,
    apply_tool_regression,
    parse_mode,
)
from agent_canary.agent.support_agent import build_agent
from agent_canary.shared.config import Settings
from agent_canary.shared.errors import ConfigurationError
from agent_canary.tools.accounts import get_account_status
from agent_canary.tools.registry import build_default_registry

from conftest import FakeModelClient, text


def _policies(settings):
    return PolicyStore.from_file(settings.policies_path).all()


def test_default_mode_is_healthy():
    assert Settings(_env_file=None).regression_mode == "none"
    assert parse_mode(None) is RegressionMode.NONE
    assert parse_mode("Tool-Output") is RegressionMode.TOOL_OUTPUT


def test_unknown_mode_is_a_configuration_error():
    with pytest.raises(ConfigurationError):
        parse_mode("chaos")
    with pytest.raises(ConfigurationError):
        build_agent(Settings(_env_file=None, regression_mode="chaos"), model_client=FakeModelClient([]))


def test_healthy_mode_leaves_policies_untouched(settings):
    original = _policies(settings)
    assert apply_policy_regression(original, RegressionMode.NONE) == original
    assert apply_policy_regression(original, RegressionMode.TOOL_OUTPUT) == original


def test_grounding_regression_changes_only_the_return_window(settings):
    original = _policies(settings)
    degraded = apply_policy_regression(original, RegressionMode.GROUNDING)
    by_id = {p.policy_id: p for p in degraded}
    assert "90 days" in by_id["POL-RETURNS-001"].content and "90-day window" in by_id["POL-RETURNS-001"].content
    assert "30" not in by_id["POL-RETURNS-001"].content
    assert by_id["POL-RETURNS-001"].version == "1.0"  # silent drift: same ID and version, different content
    for untouched in ("POL-WARRANTY-001", "POL-PREMIUM-001"):
        assert by_id[untouched] == next(p for p in original if p.policy_id == untouched)


def test_grounding_regression_does_not_mutate_source_or_leak(settings):
    apply_policy_regression(_policies(settings), RegressionMode.GROUNDING)
    reloaded = {p.policy_id: p for p in _policies(settings)}
    assert "30 days" in reloaded["POL-RETURNS-001"].content  # healthy dataset on disk and in memory is intact


def test_inert_regression_is_refused(settings):
    no_target = [p for p in _policies(settings) if p.policy_id != "POL-RETURNS-001"]
    with pytest.raises(ConfigurationError):
        apply_policy_regression(no_target, RegressionMode.GROUNDING)


def test_tool_output_regression_drops_the_field_from_successful_results_only():
    healthy = lambda account_id: get_account_status(account_id)  # noqa: E731
    degraded = apply_tool_regression(healthy, RegressionMode.TOOL_OUTPUT)
    ok = degraded("ACCT-1042")
    assert "eligibleForReplacement" not in ok and ok["supportTier"] == "Premium"
    assert degraded("ACCT-9999")["error"]["code"] == "ACCOUNT_NOT_FOUND"
    assert healthy("ACCT-1042")["eligibleForReplacement"] is True  # source unaffected
    assert apply_tool_regression(healthy, RegressionMode.NONE) is healthy


def test_tool_regression_is_still_a_structured_successful_execution():
    execution = build_default_registry(regression_mode=RegressionMode.TOOL_OUTPUT).execute(
        "get_account_status", '{"account_id": "ACCT-1042"}', "c1"
    )
    assert execution.status == "ok" and execution.error_code is None
    assert "eligibleForReplacement" not in execution.result


def test_modes_are_isolated_and_reversible():
    def instructions_for(mode):
        model = FakeModelClient([text("x")])
        agent = build_agent(Settings(_env_file=None, regression_mode=mode), model_client=model)
        agent.run("hi")
        return model.requests[0]["instructions"], agent.metadata

    healthy_a, meta_a = instructions_for("none")
    degraded, meta_g = instructions_for("grounding")
    healthy_b, meta_b = instructions_for("none")
    assert "90 days" in degraded and "30 days" not in degraded
    assert healthy_a == healthy_b and "30 days" in healthy_b
    assert meta_g.regression_mode == "grounding" and meta_g.configuration_version != meta_a.configuration_version
    assert meta_g.policy_set_hash != meta_a.policy_set_hash
    # Restoring the healthy mode yields the identical configuration.
    assert (meta_b.configuration_version, meta_b.policy_set_hash) == (meta_a.configuration_version, meta_a.policy_set_hash)


def test_tool_output_mode_changes_configuration_version_but_not_policies():
    a = build_agent(Settings(_env_file=None), model_client=FakeModelClient([])).metadata
    b = build_agent(Settings(_env_file=None, regression_mode="tool-output"), model_client=FakeModelClient([])).metadata
    assert a.policy_set_hash == b.policy_set_hash and a.configuration_version != b.configuration_version


def test_active_regression_is_announced_in_logs(caplog):
    with caplog.at_level("WARNING", logger="agent_canary"):
        build_agent(Settings(_env_file=None, regression_mode="grounding"), model_client=FakeModelClient([]))
    assert "REGRESSION MODE ACTIVE: grounding" in caplog.text
