"""Evaluation data model: statuses, assertions, observations, and scenarios."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

EVALUATION_VERSION = "1.0.0"

# Overall scenario outcomes. Only BEHAVIORAL_REGRESSION means "the agent behaved wrongly".
PASS = "PASS"
BEHAVIORAL_REGRESSION = "BEHAVIORAL_REGRESSION"
MODEL_EXECUTION_FAILURE = "MODEL_EXECUTION_FAILURE"
TOOL_EXECUTION_FAILURE = "TOOL_EXECUTION_FAILURE"
EVALUATION_FAILURE = "EVALUATION_FAILURE"
CONFIGURATION_FAILURE = "CONFIGURATION_FAILURE"

ALL_STATUSES = (
    PASS,
    BEHAVIORAL_REGRESSION,
    MODEL_EXECUTION_FAILURE,
    TOOL_EXECUTION_FAILURE,
    EVALUATION_FAILURE,
    CONFIGURATION_FAILURE,
)

# Assertion-level outcomes.
A_PASS = "pass"
A_FAIL = "fail"
A_INDETERMINATE = "indeterminate"

SEVERITIES = ("critical", "high", "medium", "low")


@dataclass(frozen=True)
class AssertionDef:
    assertion_id: str
    type: str
    params: dict[str, Any]
    severity: str
    description: str


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    version: str
    description: str
    message: str
    expected_behavior: list[str]
    assertions: list[AssertionDef]
    severity: str
    enabled: bool
    source_hash: str = ""


@dataclass(frozen=True)
class AssertionResult:
    assertion_id: str
    type: str
    description: str
    severity: str
    status: str  # A_PASS / A_FAIL / A_INDETERMINATE
    expected: Any
    actual: Any
    failure_code: str | None
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "assertionId": self.assertion_id,
            "type": self.type,
            "description": self.description,
            "severity": self.severity,
            "status": self.status,
            "expected": self.expected,
            "actual": self.actual,
            "failureCode": self.failure_code,
            "explanation": self.explanation,
        }


@dataclass(frozen=True)
class Observation:
    """What the agent actually did, as reported by POST /agent/chat."""

    correlation_id: str
    response: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    policy_references: list[dict[str, Any]] = field(default_factory=list)
    cited_policy_ids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    duration_ms: int | None = None
    model_response_ids: list[str] = field(default_factory=list)
