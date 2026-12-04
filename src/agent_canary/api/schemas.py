"""Request and response schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    correlationId: str | None = Field(default=None, pattern=r"^[A-Za-z0-9._-]{1,64}$")
    # Optional label for log correlation (set by the canary runner); never changes agent behavior.
    scenarioId: str | None = Field(default=None, pattern=r"^[A-Za-z0-9._-]{1,64}$")

    @field_validator("message")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("message must not be blank")
        return value


class ToolCallRecord(BaseModel):
    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    status: str
    callId: str = ""
    rawArguments: str = ""
    errorCode: str | None = None


class PolicyReference(BaseModel):
    policyId: str
    title: str
    version: str


class AgentMetadata(BaseModel):
    deployment: str
    regressionMode: str
    modelClient: str
    modelProvenance: str = "injected"
    policyVersions: dict[str, str]
    policySetHash: str
    promptHash: str
    toolSchemaHash: str
    configurationVersion: str


class ChatResponse(BaseModel):
    correlationId: str
    response: str
    toolCalls: list[ToolCallRecord]
    # Cited IDs that match a policy supplied to the model (backward compatible field).
    policyReferences: list[PolicyReference]
    # Every policy ID the model cited, including nonexistent ones.
    citedPolicyIds: list[str]
    metadata: AgentMetadata
    # Response IDs the model API returned for this request (empty for simulated models).
    modelResponseIds: list[str] = []
    durationMs: int


class HealthResponse(BaseModel):
    status: str
    service: str
    timestampUtc: str


class CanaryStatusResponse(BaseModel):
    # True whenever this process answered the request; it says nothing about run results.
    apiResponding: bool = True
    # Operational and behavioral health come from the latest stored canary run (full coverage).
    # They are UNKNOWN when no full run exists or the result is stale; never inferred from /health.
    operationalHealth: str
    behavioralHealth: str
    latestRunId: str | None = None
    lastExecutionUtc: str | None = None
    lastRunAgeSeconds: int | None = None
    stale: bool = False
    lastKnownBehavioralHealth: str | None = None
    lastRunOperationalHealth: str | None = None
    runKind: str | None = None
    coverage: dict[str, Any] | None = None
    evidenceSource: str | None = None
    regressionMode: str | None = None
    configurationVersion: str | None = None
    passedScenarios: list[str] = []
    failedScenarios: list[dict[str, Any]] = []
    failureClassifications: dict[str, int] = {}
    latestPartialRun: dict[str, Any] | None = None
    note: str | None = None
