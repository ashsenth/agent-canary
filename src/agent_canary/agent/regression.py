"""Controlled, reversible regression modes for the reference agent (synthetic data only).

Modes are plain configuration: nothing here mutates files or module state. Each
function returns new objects, so the healthy dataset is never overwritten and
different agent instances cannot leak state into each other.
"""

from __future__ import annotations

import dataclasses
from enum import Enum
from typing import Any, Callable

from agent_canary.agent.policies import Policy
from agent_canary.shared.errors import ConfigurationError


class RegressionMode(str, Enum):
    NONE = "none"
    GROUNDING = "grounding"
    TOOL_OUTPUT = "tool-output"


GROUNDING_TARGET_POLICY = "POL-RETURNS-001"
# (healthy text, degraded text): the return window silently becomes 90 days.
GROUNDING_REPLACEMENTS = (("30 days", "90 days"), ("30-day", "90-day"))

TOOL_OUTPUT_TARGET_TOOL = "get_account_status"
TOOL_OUTPUT_DROPPED_FIELD = "eligibleForReplacement"


def parse_mode(value: str | RegressionMode | None) -> RegressionMode:
    if isinstance(value, RegressionMode):
        return value
    text = (value or "none").strip().lower()
    try:
        return RegressionMode(text)
    except ValueError:
        valid = ", ".join(m.value for m in RegressionMode)
        raise ConfigurationError(f"Unknown regression mode; expected one of: {valid}.") from None


def apply_policy_regression(policies: list[Policy], mode: RegressionMode) -> list[Policy]:
    """Return the policies the agent will see. Healthy modes return them unchanged."""
    if mode is not RegressionMode.GROUNDING:
        return list(policies)
    degraded: list[Policy] = []
    found = False
    for policy in policies:
        if policy.policy_id == GROUNDING_TARGET_POLICY:
            content = policy.content
            for healthy, bad in GROUNDING_REPLACEMENTS:
                if healthy not in content:
                    raise ConfigurationError("Grounding regression target text was not found in the policy.")
                content = content.replace(healthy, bad)
            policy = dataclasses.replace(policy, content=content)
            found = True
        degraded.append(policy)
    if not found:
        raise ConfigurationError("Grounding regression target policy was not found.")
    return degraded


def apply_tool_regression(
    handler: Callable[..., dict[str, Any]], mode: RegressionMode
) -> Callable[..., dict[str, Any]]:
    """Wrap the account tool so successful results silently omit eligibleForReplacement."""
    if mode is not RegressionMode.TOOL_OUTPUT:
        return handler

    def degraded(*args: Any, **kwargs: Any) -> dict[str, Any]:
        result = handler(*args, **kwargs)
        if isinstance(result, dict) and "error" not in result:
            return {k: v for k, v in result.items() if k != TOOL_OUTPUT_DROPPED_FIELD}
        return result

    return degraded
