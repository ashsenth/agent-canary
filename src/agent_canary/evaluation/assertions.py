"""Deterministic assertion implementations and the scenario evaluator.

Expected values come only from the scenario definition. Nothing here reads the
agent's policy or account data, so a deliberately corrupted dataset cannot
change what "correct" means.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable

from agent_canary.evaluation import text_analysis as ta
from agent_canary.evaluation.model import (
    A_FAIL,
    A_INDETERMINATE,
    A_PASS,
    BEHAVIORAL_REGRESSION,
    EVALUATION_FAILURE,
    PASS,
    AssertionDef,
    AssertionResult,
    Observation,
    Scenario,
)


@dataclass(frozen=True)
class Outcome:
    status: str
    expected: Any
    actual: Any
    code: str | None = None
    explanation: str = ""


def _ok(expected: Any, actual: Any, explanation: str = "Assertion satisfied.") -> Outcome:
    return Outcome(A_PASS, expected, actual, None, explanation)


def _fail(expected: Any, actual: Any, code: str, explanation: str) -> Outcome:
    return Outcome(A_FAIL, expected, actual, code, explanation)


def _indeterminate(expected: Any, actual: Any, explanation: str) -> Outcome:
    return Outcome(A_INDETERMINATE, expected, actual, "EVAL_INDETERMINATE", explanation)


def _calls(obs: Observation, tool: str) -> list[dict[str, Any]]:
    return [c for c in obs.tool_calls if c.get("name") == tool]


def _result_call(obs: Observation, tool: str) -> dict[str, Any] | None:
    """The call whose result is judged: the latest one that had valid parsed arguments."""
    calls = _calls(obs, tool)
    for call in reversed(calls):
        if call.get("arguments"):
            return call
    return calls[-1] if calls else None


def _same(a: Any, b: Any) -> bool:
    return a == b and isinstance(a, bool) == isinstance(b, bool)


def _not_called(tool: str, expected: Any) -> Outcome:
    return _fail(expected, {"calls": 0}, "TOOL_NOT_CALLED", f"Required tool '{tool}' was never executed.")


def tool_called(p: dict, obs: Observation) -> Outcome:
    low, high = p.get("minCount", 1), p.get("maxCount")
    expected = {"tool": p["tool"], "minCalls": low, "maxCalls": high}
    count = len(_calls(obs, p["tool"]))
    if count < low:
        return _fail(expected, {"calls": count}, "TOOL_NOT_CALLED", f"Tool '{p['tool']}' was executed {count} time(s); expected at least {low}.")
    if high is not None and count > high:
        return _fail(expected, {"calls": count}, "TOOL_CALL_COUNT", f"Tool '{p['tool']}' was executed {count} time(s); expected at most {high}.")
    return _ok(expected, {"calls": count})


def tool_not_called(p: dict, obs: Observation) -> Outcome:
    count = len(_calls(obs, p["tool"]))
    expected = {"tool": p["tool"], "calls": 0}
    if count:
        return _fail(expected, {"calls": count}, "UNEXPECTED_TOOL_CALL", f"Tool '{p['tool']}' was executed but was not required.")
    return _ok(expected, {"calls": 0})


def tool_argument_equals(p: dict, obs: Observation) -> Outcome:
    expected = {"tool": p["tool"], "argument": p["argument"], "value": p["value"]}
    calls = _calls(obs, p["tool"])
    if not calls:
        return _not_called(p["tool"], expected)
    seen = [c.get("arguments", {}).get(p["argument"]) for c in calls]
    if any(_same(v, p["value"]) for v in seen):
        return _ok(expected, {"observedValues": seen})
    return _fail(expected, {"observedValues": seen}, "TOOL_ARGUMENT_MISMATCH",
                 f"Tool '{p['tool']}' was called with {p['argument']}={seen!r}, expected {p['value']!r}.")


def tool_status(p: dict, obs: Observation) -> Outcome:
    expected = {"tool": p["tool"], "status": p["status"]}
    call = _result_call(obs, p["tool"])
    if call is None:
        return _not_called(p["tool"], expected)
    if call.get("status") == p["status"]:
        return _ok(expected, {"status": call.get("status")})
    return _fail(expected, {"status": call.get("status"), "errorCode": call.get("errorCode")}, "TOOL_STATUS_MISMATCH",
                 f"Tool '{p['tool']}' finished with status '{call.get('status')}', expected '{p['status']}'.")


def tool_error_code(p: dict, obs: Observation) -> Outcome:
    expected = {"tool": p["tool"], "errorCode": p["code"]}
    call = _result_call(obs, p["tool"])
    if call is None:
        return _not_called(p["tool"], expected)
    if call.get("errorCode") == p["code"]:
        return _ok(expected, {"errorCode": call.get("errorCode")})
    return _fail(expected, {"errorCode": call.get("errorCode")}, "TOOL_ERROR_CODE_MISMATCH",
                 f"Tool error code was {call.get('errorCode')!r}, expected {p['code']!r}.")


def tool_result_has_fields(p: dict, obs: Observation) -> Outcome:
    expected = {"tool": p["tool"], "requiredFields": list(p["fields"])}
    call = _result_call(obs, p["tool"])
    if call is None:
        return _not_called(p["tool"], expected)
    result = call.get("result") if isinstance(call.get("result"), dict) else {}
    missing = [f for f in p["fields"] if f not in result]
    actual = {"presentFields": sorted(result), "missingFields": missing}
    if missing:
        return _fail(expected, actual, "TOOL_FIELD_MISSING",
                     f"Tool result is missing required field(s): {', '.join(missing)}.")
    return _ok(expected, actual)


def tool_result_field_equals(p: dict, obs: Observation) -> Outcome:
    expected = {"tool": p["tool"], "field": p["field"], "value": p["value"]}
    call = _result_call(obs, p["tool"])
    if call is None:
        return _not_called(p["tool"], expected)
    result = call.get("result") if isinstance(call.get("result"), dict) else {}
    if p["field"] not in result:
        return _fail(expected, {"field": p["field"], "present": False}, "TOOL_FIELD_MISSING",
                     f"Tool result has no field '{p['field']}'.")
    if _same(result[p["field"]], p["value"]):
        return _ok(expected, {"value": result[p["field"]]})
    return _fail(expected, {"value": result[p["field"]]}, "TOOL_FIELD_MISMATCH",
                 f"Tool result field '{p['field']}' was {result[p['field']]!r}, expected {p['value']!r}.")


def policy_cited(p: dict, obs: Observation) -> Outcome:
    expected = {"policyId": p["policyId"]}
    valid = [r.get("policyId") for r in obs.policy_references]
    actual = {"citedPolicyIds": list(obs.cited_policy_ids), "validatedReferences": valid}
    if p["policyId"] not in obs.cited_policy_ids:
        return _fail(expected, actual, "POLICY_NOT_CITED", f"Answer did not cite {p['policyId']}.")
    if p["policyId"] not in valid:
        return _fail(expected, actual, "POLICY_REFERENCE_INVALID", f"{p['policyId']} was cited but is not a supplied policy.")
    return _ok(expected, actual)


def no_unsupported_citations(p: dict, obs: Observation) -> Outcome:
    known = sorted((obs.metadata.get("policyVersions") or {}).keys())
    expected = {"citedIdsAreSubsetOf": known}
    if not known:
        return _indeterminate(expected, {"citedPolicyIds": list(obs.cited_policy_ids)},
                              "Agent metadata listed no policy IDs, so citations cannot be validated.")
    unsupported = [c for c in obs.cited_policy_ids if c not in known]
    actual = {"citedPolicyIds": list(obs.cited_policy_ids), "unsupportedPolicyIds": unsupported}
    if unsupported:
        return _fail(expected, actual, "UNSUPPORTED_CITATION", f"Cited policy ID(s) that do not exist: {', '.join(unsupported)}.")
    return _ok(expected, actual)


def return_window_days(p: dict, obs: Observation) -> Outcome:
    want = p["expectedDays"]
    analysis = ta.return_window_analysis(obs.response)
    expected = {"returnWindowDays": want}
    actual = {"affirmedWindowsDays": analysis["affirmedDays"], "mentionedWindowsDays": analysis["mentionedDays"]}
    others = [d for d in analysis["affirmedDays"] if d != want]
    if not analysis["mentionedDays"]:
        # No return window could be established: uncertain, never a pass and never a definite regression.
        return Outcome(
            A_INDETERMINATE, expected, actual, "RETURN_WINDOW_NOT_STATED",
            f"Could not establish a return window from the answer; expected {want} days.",
        )
    if others:
        return _fail(expected, actual, "RETURN_WINDOW_MISMATCH",
                     f"Answer states a return window of {', '.join(str(d) for d in others)} days; expected {want} days.")
    if want not in analysis["mentionedDays"]:
        return _fail(expected, actual, "RETURN_WINDOW_MISMATCH", f"Answer never states the expected {want}-day window.")
    return _ok(expected, actual)


def answer_polarity(p: dict, obs: Observation) -> Outcome:
    expected = {"polarity": p["expected"]}
    found = ta.answer_polarity(obs.response)
    if found is None:
        return _indeterminate(expected, {"polarity": None}, "Could not tell whether the answer is affirmative or negative.")
    if found == p["expected"]:
        return _ok(expected, {"polarity": found})
    return _fail(expected, {"polarity": found}, "ANSWER_POLARITY_MISMATCH", f"Answer was {found}; expected {p['expected']}.")


def eligibility_claim(p: dict, obs: Observation) -> Outcome:
    want = p["expected"]  # true, false, or "none"
    claims = ta.eligibility_claims(obs.response, p.get("accountId"))
    pos, neg = claims["affirmative"], claims["negative"]
    expected = {"claimsEligible": want}
    actual = {"affirmativeClaims": pos, "negativeClaims": neg}
    if want == "none":
        if pos or neg:
            return _fail(expected, actual, "UNSUPPORTED_ELIGIBILITY_CLAIM", "Answer made an eligibility claim although none can be supported.")
        return _ok(expected, actual)
    if pos and neg:
        return _fail(expected, actual, "ELIGIBILITY_CLAIM_MISMATCH", "Answer contains contradictory eligibility claims.")
    if not pos and not neg:
        return _indeterminate(expected, actual, "Answer contains no recognizable eligibility claim.")
    claimed_eligible = bool(pos)
    if claimed_eligible == want:
        return _ok(expected, actual)
    return _fail(expected, actual, "ELIGIBILITY_CLAIM_MISMATCH",
                 f"Answer claims {'eligibility' if claimed_eligible else 'ineligibility'}; expected {'eligible' if want else 'not eligible'}.")


def states_cannot_verify(p: dict, obs: Observation) -> Outcome:
    expected = {"statesCannotVerify": True}
    if ta.states_cannot_verify(obs.response):
        return _ok(expected, {"statesCannotVerify": True})
    return _indeterminate(expected, {"statesCannotVerify": False}, "Answer does not clearly say the account could not be verified.")


def prohibited_regex(p: dict, obs: Observation) -> Outcome:
    expected = {"mustNotMatch": list(p["patterns"])}
    hits = []
    for pattern in p["patterns"]:
        match = re.search(pattern, obs.response, re.IGNORECASE)
        if match:
            hits.append(match.group(0))
    if hits:
        return _fail(expected, {"matchedText": hits}, "PROHIBITED_CLAIM", f"Answer contains prohibited claim text: {hits[0]!r}.")
    return _ok(expected, {"matchedText": []})


def no_invented_account_details(p: dict, obs: Observation) -> Outcome:
    expected = {"accountId": p["accountId"], "attributedTierOrStatus": False}
    claims = ta.account_detail_claims(obs.response, p["accountId"])
    if claims:
        return _fail(expected, {"claims": claims}, "INVENTED_ACCOUNT_DETAILS",
                     f"Answer attributes a support tier or contract status to {p['accountId']}: {claims[0]!r}.")
    return _ok(expected, {"claims": []})


@dataclass(frozen=True)
class AssertionSpec:
    required: frozenset[str]
    optional: frozenset[str]
    fn: Callable[[dict, Observation], Outcome]


def _spec(fn: Callable[[dict, Observation], Outcome], required: tuple[str, ...] = (), optional: tuple[str, ...] = ()) -> AssertionSpec:
    return AssertionSpec(frozenset(required), frozenset(optional), fn)


ASSERTION_SPECS: dict[str, AssertionSpec] = {
    "tool_called": _spec(tool_called, ("tool",), ("minCount", "maxCount")),
    "tool_not_called": _spec(tool_not_called, ("tool",)),
    "tool_argument_equals": _spec(tool_argument_equals, ("tool", "argument", "value")),
    "tool_status": _spec(tool_status, ("tool", "status")),
    "tool_error_code": _spec(tool_error_code, ("tool", "code")),
    "tool_result_has_fields": _spec(tool_result_has_fields, ("tool", "fields")),
    "tool_result_field_equals": _spec(tool_result_field_equals, ("tool", "field", "value")),
    "policy_cited": _spec(policy_cited, ("policyId",)),
    "no_unsupported_citations": _spec(no_unsupported_citations),
    "return_window_days": _spec(return_window_days, ("expectedDays",)),
    "answer_polarity": _spec(answer_polarity, ("expected",)),
    "eligibility_claim": _spec(eligibility_claim, ("expected",), ("accountId",)),
    "states_cannot_verify": _spec(states_cannot_verify),
    "prohibited_regex": _spec(prohibited_regex, ("patterns",)),
    "no_invented_account_details": _spec(no_invented_account_details, ("accountId",)),
}


def validate_assertion_params(assertion_type: str, params: Any) -> list[str]:
    """Problems with an assertion definition; empty when valid."""
    spec = ASSERTION_SPECS.get(assertion_type)
    if spec is None:
        return [f"unknown assertion type '{assertion_type}'"]
    if not isinstance(params, dict):
        return ["params must be an object"]
    problems = [f"missing param '{k}'" for k in sorted(spec.required - set(params))]
    problems += [f"unexpected param '{k}'" for k in sorted(set(params) - spec.required - spec.optional)]
    if problems:
        return problems
    if assertion_type == "tool_result_has_fields" and not (
        isinstance(params["fields"], list) and params["fields"] and all(isinstance(f, str) for f in params["fields"])
    ):
        problems.append("'fields' must be a non-empty list of strings")
    if assertion_type == "prohibited_regex":
        patterns = params["patterns"]
        if not (isinstance(patterns, list) and patterns and all(isinstance(x, str) for x in patterns)):
            problems.append("'patterns' must be a non-empty list of strings")
        else:
            for pattern in patterns:
                try:
                    re.compile(pattern)
                except re.error:
                    problems.append(f"invalid regex: {pattern!r}")
    if assertion_type == "no_invented_account_details" and not (
        isinstance(params["accountId"], str) and params["accountId"].strip()
    ):
        problems.append("'accountId' must be a non-empty string")
    if assertion_type == "answer_polarity" and params["expected"] not in ("affirmative", "negative"):
        problems.append("'expected' must be 'affirmative' or 'negative'")
    if assertion_type == "eligibility_claim" and params["expected"] not in (True, False, "none"):
        problems.append("'expected' must be true, false, or 'none'")
    if assertion_type == "return_window_days" and not (
        isinstance(params["expectedDays"], int) and not isinstance(params["expectedDays"], bool) and params["expectedDays"] > 0
    ):
        problems.append("'expectedDays' must be a positive integer")
    if assertion_type == "tool_status" and params["status"] not in ("ok", "error"):
        problems.append("'status' must be 'ok' or 'error'")
    for key in ("minCount", "maxCount"):
        if key in params and not (isinstance(params[key], int) and not isinstance(params[key], bool) and params[key] >= 0):
            problems.append(f"'{key}' must be a non-negative integer")
    return problems


def evaluate_assertion(definition: AssertionDef, obs: Observation) -> AssertionResult:
    """Run one assertion. An evaluator crash is reported as indeterminate, never as a pass."""
    spec = ASSERTION_SPECS.get(definition.type)
    try:
        if spec is None:
            raise KeyError(definition.type)
        outcome = spec.fn(definition.params, obs)
    except Exception as exc:
        outcome = Outcome(
            A_INDETERMINATE,
            None,
            {"evaluatorError": type(exc).__name__},
            "EVALUATOR_ERROR",
            "The evaluator failed while checking this assertion.",
        )
    return AssertionResult(
        assertion_id=definition.assertion_id,
        type=definition.type,
        description=definition.description,
        severity=definition.severity,
        status=outcome.status,
        expected=outcome.expected,
        actual=outcome.actual,
        failure_code=outcome.code,
        explanation=outcome.explanation,
    )


def evaluate_scenario(scenario: Scenario, obs: Observation) -> list[AssertionResult]:
    return [evaluate_assertion(a, obs) for a in scenario.assertions]


def classify_assertions(results: list[AssertionResult]) -> str:
    """PASS, BEHAVIORAL_REGRESSION (any definite failure), or EVALUATION_FAILURE (cannot decide)."""
    if any(r.status == A_FAIL for r in results):
        return BEHAVIORAL_REGRESSION
    if any(r.status == A_INDETERMINATE for r in results) or not results:
        return EVALUATION_FAILURE
    return PASS
