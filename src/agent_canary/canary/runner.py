"""Canary runner: invokes the agent over HTTP, evaluates scenarios, and captures evidence.

The runner never imports the reference agent or its data. It only talks to the
agent's HTTP contract, so it measures what a client would actually observe.
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Protocol, Sequence

import httpx

from agent_canary.canary.results import ResultStore
from agent_canary.canary.scenarios import ScenarioLoadResult
from agent_canary.evaluation import model as m
from agent_canary.evaluation.assertions import classify_assertions, evaluate_scenario
from agent_canary.evaluation.model import Observation, Scenario

logger = logging.getLogger(__name__)

RESULT_SCHEMA_VERSION = "1.1"

LIVE_FOUNDRY = "LIVE_FOUNDRY"
MOCKED = "MOCKED"
OFFLINE = "OFFLINE"  # reserved: evaluation of stored responses with no agent invocation
UNKNOWN_SOURCE = "UNKNOWN"  # provenance could not be established

# Tool errors that mean the application-side tool itself broke (mirrors tools.registry).
_INTERNAL_TOOL_FAILURES = frozenset({"TOOL_FAILED", "TOOL_BAD_RESULT"})


@dataclass
class InvocationOutcome:
    http_status: int | None
    body: dict[str, Any] | None
    transport_error: str | None
    duration_ms: int


class AgentInvoker(Protocol):
    def check_health(self) -> bool: ...

    def invoke(self, message: str, correlation_id: str, scenario_id: str) -> InvocationOutcome: ...


class HttpAgentInvoker:
    """Calls GET /health and POST /agent/chat through any httpx client (live server or TestClient)."""

    def __init__(self, client: httpx.Client) -> None:
        self._client = client

    def check_health(self) -> bool:
        try:
            response = self._client.get("/health")
            return response.status_code == 200 and response.json().get("status") == "healthy"
        except (httpx.HTTPError, ValueError, AttributeError):
            return False

    def invoke(self, message: str, correlation_id: str, scenario_id: str) -> InvocationOutcome:
        started = time.perf_counter()
        try:
            response = self._client.post(
                "/agent/chat",
                json={"message": message, "correlationId": correlation_id, "scenarioId": scenario_id},
            )
        except httpx.HTTPError as exc:
            return InvocationOutcome(None, None, type(exc).__name__, int((time.perf_counter() - started) * 1000))
        elapsed = int((time.perf_counter() - started) * 1000)
        try:
            body = response.json()
        except ValueError:
            body = None
        return InvocationOutcome(response.status_code, body if isinstance(body, dict) else None, None, elapsed)


@dataclass
class RunReport:
    summary: dict[str, Any]
    evidence: list[dict[str, Any]] = field(default_factory=list)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{moment.microsecond // 1000:03d}Z"


def new_run_id(now: datetime | None = None) -> str:
    stamp = (now or utc_now()).strftime("%Y%m%dT%H%M%SZ")
    return f"run-{stamp}-{uuid.uuid4().hex[:8]}"


def parse_observation(body: Any, correlation_id: str) -> Observation | None:
    """Turn a /agent/chat 200 body into an Observation, or None if it violates the contract."""
    if not isinstance(body, dict):
        return None
    response, tool_calls = body.get("response"), body.get("toolCalls")
    references, cited = body.get("policyReferences"), body.get("citedPolicyIds", [])
    metadata = body.get("metadata", {})
    if not (isinstance(response, str) and isinstance(tool_calls, list) and all(isinstance(t, dict) for t in tool_calls)):
        return None
    if not (isinstance(references, list) and all(isinstance(r, dict) for r in references)):
        return None
    if not (isinstance(cited, list) and all(isinstance(c, str) for c in cited) and isinstance(metadata, dict)):
        return None
    response_ids = body.get("modelResponseIds", [])
    if not (isinstance(response_ids, list) and all(isinstance(i, str) for i in response_ids)):
        return None
    duration = body.get("durationMs")
    return Observation(
        correlation_id=str(body.get("correlationId", correlation_id)),
        response=response,
        tool_calls=tool_calls,
        policy_references=references,
        cited_policy_ids=cited,
        metadata=metadata,
        duration_ms=duration if isinstance(duration, int) else None,
        model_response_ids=response_ids,
    )


def _http_failure(status: int, body: dict[str, Any] | None) -> tuple[str, str, str]:
    """(classification, failure code, message) for a non-200 agent response."""
    error = body.get("error") if isinstance(body, dict) else None
    code = error.get("code") if isinstance(error, dict) and isinstance(error.get("code"), str) else None
    if status == 503 and code == "LIVE_NOT_AUTHORIZED":
        return m.CONFIGURATION_FAILURE, "LIVE_NOT_AUTHORIZED", "The agent refused to use a live model: live execution is not authorized on that server."
    if status == 503 and code == "agent_not_configured":
        return m.CONFIGURATION_FAILURE, "AGENT_NOT_CONFIGURED", "The agent reports it is not configured."
    if status == 422:
        return m.CONFIGURATION_FAILURE, "REQUEST_REJECTED", "The agent rejected the scenario input as invalid."
    if status == 404:
        return m.CONFIGURATION_FAILURE, "AGENT_ENDPOINT_NOT_FOUND", "The agent endpoint was not found."
    if status == 500:
        return m.MODEL_EXECUTION_FAILURE, "AGENT_INTERNAL_ERROR", "The agent failed with an internal error."
    return (
        m.MODEL_EXECUTION_FAILURE,
        code.upper() if code else f"HTTP_{status}",
        f"The agent could not produce a response (HTTP {status}).",
    )


def _evidence_source(metadata: dict[str, Any], response_ids: list[str]) -> tuple[str, str]:
    """Provenance of an observation, derived only from what the agent reported.

    LIVE_FOUNDRY needs both a real Foundry client instance (not just a class name) and
    at least one model response ID. A runner flag or hint never establishes provenance.
    This is not independent attestation: an agent server that lies can still mislabel itself.
    """
    provenance = metadata.get("modelProvenance")
    if provenance == "foundry":
        if any(isinstance(i, str) and i for i in response_ids):
            return LIVE_FOUNDRY, "foundry-client-with-response-ids"
        return UNKNOWN_SOURCE, "foundry-client-without-response-ids"
    if provenance == "injected":
        return MOCKED, "injected-model-client"
    return UNKNOWN_SOURCE, "no-provenance-reported"


class CanaryRunner:
    def __init__(
        self,
        invoker: AgentInvoker,
        scenarios: ScenarioLoadResult,
        store: ResultStore | None = None,
        *,
        clock: Callable[[], datetime] = utc_now,
        run_id_factory: Callable[[], str] | None = None,
    ) -> None:
        self._invoker = invoker
        self._scenarios = scenarios
        self._store = store
        self._clock = clock
        self._run_id_factory = run_id_factory or (lambda: new_run_id(self._clock()))

    def run(self, scenario_ids: Sequence[str] | None = None) -> RunReport:
        run_id = self._run_id_factory()
        started = self._clock()
        began = time.perf_counter()
        health_ok = self._invoker.check_health()
        logger.info("canary_run_started run_id=%s operational_health_ok=%s", run_id, health_ok)

        evidence: list[dict[str, Any]] = []
        skipped: list[str] = []
        wanted = list(scenario_ids) if scenario_ids else None
        known = {s.scenario_id: s for s in self._scenarios.scenarios}

        for error in self._scenarios.errors:
            evidence.append(self._config_failure(run_id, error.scenario_id or error.file, None, "SCENARIO_INVALID", error.message))
        if wanted:
            for sid in wanted:
                if sid not in known and not any(e.scenario_id == sid for e in self._scenarios.errors):
                    evidence.append(self._config_failure(run_id, sid, None, "SCENARIO_NOT_FOUND", "Requested scenario does not exist."))
        for scenario in self._scenarios.scenarios:
            if wanted and scenario.scenario_id not in wanted:
                continue
            if not scenario.enabled:
                skipped.append(scenario.scenario_id)
                continue
            evidence.append(self._execute(scenario, run_id))

        for item in evidence:
            if self._store:
                self._store.save_scenario_result(run_id, item)
        summary = summarize_run(
            run_id,
            started,
            self._clock(),
            evidence,
            health_ok,
            skipped,
            int((time.perf_counter() - began) * 1000),
            [s.scenario_id for s in self._scenarios.scenarios if s.enabled],
        )
        if self._store:
            self._store.save_run_summary(summary)
        logger.info(
            "canary_run_completed run_id=%s behavioral_health=%s operational_health=%s passed=%d failed=%d",
            run_id,
            summary["behavioralHealth"],
            summary["operationalHealth"],
            summary["totals"]["passed"],
            summary["totals"]["failed"],
        )
        return RunReport(summary, evidence)

    def _execute(self, scenario: Scenario, run_id: str) -> dict[str, Any]:
        correlation_id = f"{run_id}-{scenario.scenario_id}"
        timestamp = _iso(self._clock())
        logger.info("scenario_started run_id=%s correlation_id=%s scenario_id=%s", run_id, correlation_id, scenario.scenario_id)
        outcome = self._invoker.invoke(scenario.message, correlation_id, scenario.scenario_id)

        observation: Observation | None = None
        failure: tuple[str, str, str] | None = None
        operational = "HEALTHY"
        if outcome.transport_error:
            failure = (m.MODEL_EXECUTION_FAILURE, "AGENT_UNREACHABLE", f"Could not reach the agent ({outcome.transport_error}).")
            operational = "UNAVAILABLE"
        elif outcome.http_status != 200:
            failure = _http_failure(outcome.http_status or 0, outcome.body)
            operational = "UNKNOWN" if failure[0] == m.CONFIGURATION_FAILURE and outcome.http_status == 422 else "DEGRADED"
        else:
            observation = parse_observation(outcome.body, correlation_id)
            if observation is None:
                failure = (m.EVALUATION_FAILURE, "INVALID_AGENT_RESPONSE", "The agent response did not match the expected contract.")

        results: list[m.AssertionResult] = []
        status = failure[0] if failure else m.PASS
        if observation is not None:
            results = evaluate_scenario(scenario, observation)
            internal = [c for c in observation.tool_calls if c.get("errorCode") in _INTERNAL_TOOL_FAILURES]
            if internal:
                operational = "DEGRADED"
                status = m.TOOL_EXECUTION_FAILURE
                failure = (status, str(internal[0].get("errorCode")), "A tool failed internally while the agent was serving the request.")
            else:
                status = classify_assertions(results)
                if status == m.EVALUATION_FAILURE:
                    codes = [r.failure_code for r in results if r.status == m.A_INDETERMINATE]
                    failure = (status, codes[0] or "EVAL_INDETERMINATE", "The evaluator could not determine correctness for one or more assertions.")
                elif status == m.BEHAVIORAL_REGRESSION:
                    first = next(r for r in results if r.status == m.A_FAIL)
                    failure = (status, first.failure_code or "ASSERTION_FAILED", first.explanation)

        evidence = self._build_evidence(scenario, run_id, correlation_id, timestamp, outcome, observation, results, status, failure, operational)
        logger.info(
            "scenario_evaluated run_id=%s correlation_id=%s scenario_id=%s status=%s failure_code=%s duration_ms=%s",
            run_id,
            correlation_id,
            scenario.scenario_id,
            status,
            failure[1] if failure else "-",
            evidence["durationMs"],
        )
        return evidence

    def _build_evidence(
        self,
        scenario: Scenario,
        run_id: str,
        correlation_id: str,
        timestamp: str,
        outcome: InvocationOutcome,
        observation: Observation | None,
        results: list[m.AssertionResult],
        status: str,
        failure: tuple[str, str, str] | None,
        operational: str,
    ) -> dict[str, Any]:
        metadata = observation.metadata if observation else {}
        response_ids = observation.model_response_ids if observation else []
        source, basis = _evidence_source(metadata, response_ids) if observation else (UNKNOWN_SOURCE, "no-agent-response")
        if outcome.transport_error or (outcome.http_status not in (None, 200)):
            execution_status = "FAILED"
        else:
            execution_status = "COMPLETED"
        if observation is None:
            evaluation_status = "NOT_EVALUATED"
        elif any(r.failure_code == "EVALUATOR_ERROR" for r in results):
            evaluation_status = "ERROR"
        elif any(r.status == m.A_INDETERMINATE for r in results):
            evaluation_status = "INDETERMINATE"
        else:
            evaluation_status = "EVALUATED"
        if status == m.PASS:
            behavioral = "HEALTHY"
        elif status == m.BEHAVIORAL_REGRESSION:
            behavioral = "DEGRADED"
        else:
            behavioral = "UNKNOWN"
        failed = [r.assertion_id for r in results if r.status == m.A_FAIL]
        return {
            "schemaVersion": RESULT_SCHEMA_VERSION,
            "runId": run_id,
            "correlationId": observation.correlation_id if observation else correlation_id,
            "scenarioId": scenario.scenario_id,
            "scenarioVersion": scenario.version,
            "scenarioHash": scenario.source_hash,
            "timestampUtc": timestamp,
            "evidenceSource": source,
            "evidenceSourceBasis": basis,
            "modelProvenance": metadata.get("modelProvenance"),
            "modelResponseIds": list(response_ids),
            "input": {"message": scenario.message},
            "regressionMode": metadata.get("regressionMode", "UNKNOWN"),
            "configurationVersion": metadata.get("configurationVersion", "UNKNOWN"),
            "deployment": metadata.get("deployment"),
            "policyVersions": metadata.get("policyVersions", {}),
            "policySetHash": metadata.get("policySetHash"),
            "promptHash": metadata.get("promptHash"),
            "evaluationVersion": m.EVALUATION_VERSION,
            "severity": scenario.severity,
            "operationalHealth": operational,
            "behavioralHealth": behavioral,
            "executionStatus": execution_status,
            "evaluationStatus": evaluation_status,
            "overallStatus": status,
            "failure": (
                {"classification": failure[0], "code": failure[1], "message": failure[2]} if failure else None
            ),
            "assertions": [r.to_dict() for r in results],
            "failedAssertions": failed,
            "indeterminateAssertions": [r.assertion_id for r in results if r.status == m.A_INDETERMINATE],
            "expected": {
                "behavior": list(scenario.expected_behavior),
                "assertions": {r.assertion_id: r.expected for r in results},
            },
            "actual": {
                "response": observation.response if observation else None,
                "toolCalls": [
                    {
                        "name": c.get("name"),
                        "arguments": c.get("arguments"),
                        "status": c.get("status"),
                        "errorCode": c.get("errorCode"),
                        "result": c.get("result"),
                    }
                    for c in (observation.tool_calls if observation else [])
                ],
                "assertions": {r.assertion_id: r.actual for r in results},
            },
            "toolCalls": observation.tool_calls if observation else [],
            "policyReferences": observation.policy_references if observation else [],
            "citedPolicyIds": observation.cited_policy_ids if observation else [],
            "durationMs": (observation.duration_ms if observation and observation.duration_ms is not None else outcome.duration_ms),
            "clientDurationMs": outcome.duration_ms,
            "httpStatus": outcome.http_status,
        }

    def _config_failure(self, run_id: str, scenario_id: str, version: str | None, code: str, message: str) -> dict[str, Any]:
        timestamp = _iso(self._clock())
        logger.info("scenario_evaluated run_id=%s scenario_id=%s status=%s failure_code=%s", run_id, scenario_id, m.CONFIGURATION_FAILURE, code)
        safe_id = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in scenario_id)[:100] or "unknown"
        return {
            "schemaVersion": RESULT_SCHEMA_VERSION,
            "runId": run_id,
            "correlationId": f"{run_id}-{safe_id}"[:64],
            "scenarioId": safe_id,
            "scenarioVersion": version,
            "scenarioHash": None,
            "timestampUtc": timestamp,
            "evidenceSource": UNKNOWN_SOURCE,
            "evidenceSourceBasis": "not-executed",
            "modelProvenance": None,
            "modelResponseIds": [],
            "input": None,
            "regressionMode": "UNKNOWN",
            "configurationVersion": "UNKNOWN",
            "deployment": None,
            "policyVersions": {},
            "policySetHash": None,
            "promptHash": None,
            "evaluationVersion": m.EVALUATION_VERSION,
            "severity": None,
            "operationalHealth": "UNKNOWN",
            "behavioralHealth": "UNKNOWN",
            "executionStatus": "NOT_EXECUTED",
            "evaluationStatus": "NOT_EVALUATED",
            "overallStatus": m.CONFIGURATION_FAILURE,
            "failure": {"classification": m.CONFIGURATION_FAILURE, "code": code, "message": message},
            "assertions": [],
            "failedAssertions": [],
            "indeterminateAssertions": [],
            "expected": {"behavior": [], "assertions": {}},
            "actual": {"response": None, "toolCalls": [], "assertions": {}},
            "toolCalls": [],
            "policyReferences": [],
            "citedPolicyIds": [],
            "durationMs": 0,
            "clientDurationMs": 0,
            "httpStatus": None,
        }


def summarize_run(
    run_id: str,
    started: datetime,
    completed: datetime,
    evidence: list[dict[str, Any]],
    health_ok: bool,
    skipped: list[str],
    duration_ms: int,
    enabled_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Roll scenario evidence up into run-level operational and behavioral health.

    Coverage is explicit: only a run that executed every enabled scenario can be HEALTHY.
    A passing subset is PARTIAL, and any definite regression is DEGRADED either way.
    """
    executed = [e for e in evidence if e["executionStatus"] != "NOT_EXECUTED"]
    passed = [e["scenarioId"] for e in evidence if e["overallStatus"] == m.PASS]
    failed = [e for e in evidence if e["overallStatus"] != m.PASS]
    classifications: dict[str, int] = {}
    for e in failed:
        classifications[e["overallStatus"]] = classifications.get(e["overallStatus"], 0) + 1

    enabled = sorted(set(enabled_ids or []))
    executed_ids = sorted({e["scenarioId"] for e in executed})
    missing = [sid for sid in enabled if sid not in executed_ids]
    complete = bool(enabled) and not missing
    coverage = {
        "enabledScenarios": enabled,
        "executedScenarios": executed_ids,
        "missingScenarios": missing,
        "complete": complete,
    }

    if not health_ok:
        operational = "UNAVAILABLE"
    elif not executed:
        operational = "UNKNOWN"
    elif any(e["operationalHealth"] in ("DEGRADED", "UNAVAILABLE") for e in evidence):
        operational = "DEGRADED"
    else:
        operational = "HEALTHY"

    if any(e["overallStatus"] == m.BEHAVIORAL_REGRESSION for e in evidence):
        behavioral = "DEGRADED"
    elif evidence and not failed:
        behavioral = "HEALTHY" if complete else "PARTIAL"
    else:
        behavioral = "UNKNOWN"  # nothing ran, or some scenario could not be judged

    def single(key: str) -> Any:
        values = {e[key] for e in evidence if e[key] not in (None, "UNKNOWN")}
        return next(iter(values)) if len(values) == 1 else ("MIXED" if values else "UNKNOWN")

    sources = {e["evidenceSource"] for e in evidence}

    return {
        "schemaVersion": RESULT_SCHEMA_VERSION,
        "runId": run_id,
        "timestampUtc": _iso(started),
        "completedUtc": _iso(completed),
        "runKind": "FULL" if complete else "PARTIAL",
        "coverage": coverage,
        "evidenceSource": next(iter(sources)) if len(sources) == 1 else ("MIXED" if sources else "UNKNOWN"),
        "regressionMode": single("regressionMode"),
        "configurationVersion": single("configurationVersion"),
        "deployment": single("deployment"),
        "policySetHash": single("policySetHash"),
        "evaluationVersion": m.EVALUATION_VERSION,
        "operationalHealth": operational,
        "behavioralHealth": behavioral,
        "totals": {
            "scenarios": len(evidence),
            "passed": len(passed),
            "failed": len(failed),
            "skipped": len(skipped),
        },
        "passedScenarios": passed,
        "failedScenarios": [
            {
                "scenarioId": e["scenarioId"],
                "overallStatus": e["overallStatus"],
                "failedAssertions": e["failedAssertions"],
                "failureCode": (e["failure"] or {}).get("code"),
                "correlationId": e["correlationId"],
            }
            for e in failed
        ],
        "skippedScenarios": skipped,
        "failureClassifications": classifications,
        "scenarios": [
            {
                "scenarioId": e["scenarioId"],
                "scenarioVersion": e["scenarioVersion"],
                "overallStatus": e["overallStatus"],
                "correlationId": e["correlationId"],
                "durationMs": e["durationMs"],
            }
            for e in evidence
        ],
        "durationMs": duration_ms,
    }
