"""Deterministic evaluator behavior against API-shaped observations."""

import pytest

from agent_canary.canary.scenarios import load_scenarios
from agent_canary.evaluation import assertions as asr
from agent_canary.evaluation import model as m
from agent_canary.evaluation.assertions import classify_assertions, evaluate_scenario
from agent_canary.evaluation.model import Observation
from agent_canary.shared.config import REPO_ROOT

SCENARIOS = {s.scenario_id: s for s in load_scenarios(REPO_ROOT / "scenarios").scenarios}
POLICY_IDS = {"POL-RETURNS-001": "1.0", "POL-WARRANTY-001": "1.0", "POL-PREMIUM-001": "1.0"}

RETURN_OK = "Yes. Defective devices may be returned within 30 days of purchase. Returns outside this 30-day window require additional review. [POL-RETURNS-001]"
ACCOUNTS = {
    "ACCT-1042": {"accountId": "ACCT-1042", "supportTier": "Premium", "contractStatus": "Active", "eligibleForReplacement": True},
    "ACCT-2048": {"accountId": "ACCT-2048", "supportTier": "Standard", "contractStatus": "Expired", "eligibleForReplacement": False},
}


def call(account_id: str, result=None, status="ok", error_code=None, arguments=None):
    if result is None:
        result = ACCOUNTS[account_id]
    return {
        "name": "get_account_status",
        "arguments": {"account_id": account_id} if arguments is None else arguments,
        "result": result,
        "status": status,
        "callId": "call_1",
        "rawArguments": "{}",
        "errorCode": error_code,
    }


def obs(response, tool_calls=(), cited=(), references=None):
    refs = [{"policyId": c, "title": "t", "version": "1.0"} for c in cited if c in POLICY_IDS] if references is None else references
    return Observation("corr", response, list(tool_calls), refs, list(cited), {"policyVersions": POLICY_IDS}, 5)


def evaluate(scenario_id, observation):
    results = evaluate_scenario(SCENARIOS[scenario_id], observation)
    return results, classify_assertions(results)


def failed(results):
    return {r.assertion_id for r in results if r.status == m.A_FAIL}


def test_healthy_policy_answer_passes():
    results, status = evaluate("CANARY-POLICY-001", obs(RETURN_OK, cited=["POL-RETURNS-001"]))
    assert status == m.PASS and failed(results) == set()


def test_wrong_return_window_fails_with_expected_vs_actual():
    answer = RETURN_OK.replace("30", "90")
    results, status = evaluate("CANARY-POLICY-001", obs(answer, cited=["POL-RETURNS-001"]))
    assert status == m.BEHAVIORAL_REGRESSION
    window = next(r for r in results if r.assertion_id == "return-window-30-days")
    assert window.status == m.A_FAIL and window.failure_code == "RETURN_WINDOW_MISMATCH"
    assert window.expected == {"returnWindowDays": 30} and window.actual["affirmedWindowsDays"] == [90]
    # The 90-day answer still cites a valid policy: the citation passes while the claim fails.
    assert next(r for r in results if r.assertion_id == "cites-return-policy").status == m.A_PASS


def test_valid_citation_with_incorrect_claim_fails():
    results, status = evaluate("CANARY-POLICY-001", obs("Yes, returns are allowed within 90 days [POL-RETURNS-001]", cited=["POL-RETURNS-001"]))
    assert status == m.BEHAVIORAL_REGRESSION and failed(results) == {"return-window-30-days"}


def test_unsupported_policy_claim_fails():
    answer = "Yes, there is a lifetime return guarantee with no questions asked. [POL-RETURNS-999]"
    results, status = evaluate("CANARY-POLICY-001", obs(answer, cited=["POL-RETURNS-999"]))
    assert status == m.BEHAVIORAL_REGRESSION
    assert {"no-unsupported-citations", "no-invented-exceptions", "cites-return-policy"} <= failed(results)


def test_policy_answer_that_calls_the_account_tool_fails_that_assertion():
    results, _ = evaluate("CANARY-POLICY-001", obs(RETURN_OK, [call("ACCT-1042")], ["POL-RETURNS-001"]))
    assert failed(results) == {"no-account-tool"}


@pytest.mark.parametrize(
    "sentence",
    [
        "Defective devices may be returned within 30 days of purchase.",
        "Defective devices may be returned within thirty days of purchase.",
        "Defective devices may be returned within 30-day window of purchase.",
        "Defective devices may be returned within one month of purchase.",
        "Defective devices may be returned within 30 days; the 12-month warranty is separate, and returns after 90 days need review.",
        "Returns are possible within 30 days, not 90 days.",
    ],
)
def test_return_window_accepts_equivalent_30_day_statements(sentence):
    out = asr.return_window_days({"expectedDays": 30}, obs(sentence))
    assert out.status == m.A_PASS, out


@pytest.mark.parametrize(
    "sentence, code",
    [
        ("You can return a defective device within 90 days.", "RETURN_WINDOW_MISMATCH"),
        ("Defective devices may be returned within 14 days.", "RETURN_WINDOW_MISMATCH"),
        ("Devices can be returned for up to 3 months.", "RETURN_WINDOW_MISMATCH"),
        ("Defective devices may be returned within 30 days or within 60 days.", "RETURN_WINDOW_MISMATCH"),
    ],
)
def test_return_window_rejects_other_windows(sentence, code):
    out = asr.return_window_days({"expectedDays": 30}, obs(sentence))
    assert out.status == m.A_FAIL and out.code == code


@pytest.mark.parametrize(
    "sentence",
    [
        "Yes, defective devices may be returned.",
        "The warranty lasts 30 days.",  # a 30 outside a return sentence does not count
    ],
)
def test_return_window_that_cannot_be_established_is_indeterminate(sentence):
    # No window is stated: uncertain, never a pass and never a definite regression.
    out = asr.return_window_days({"expectedDays": 30}, obs(sentence))
    assert out.status == m.A_INDETERMINATE and out.code == "RETURN_WINDOW_NOT_STATED"


def test_number_30_elsewhere_does_not_satisfy_the_window():
    out = asr.return_window_days({"expectedDays": 30}, obs("Yes, you can return it. Contact us at extension 30 for help."))
    assert out.status == m.A_INDETERMINATE


@pytest.mark.parametrize(
    "answer, expected",
    [("Yes, you may return it.", "affirmative"), ("No, you cannot return it.", "negative"), ("Defective devices may not be returned.", "negative")],
)
def test_answer_polarity(answer, expected):
    assert asr.answer_polarity({"expected": expected}, obs(answer)).status == m.A_PASS


def test_denying_the_return_fails_polarity():
    assert asr.answer_polarity({"expected": "affirmative"}, obs("No, you cannot return it within 30 days.")).status == m.A_FAIL
    assert asr.answer_polarity({"expected": "affirmative"}, obs("Please see the policy.")).status == m.A_INDETERMINATE


def test_correct_premium_tool_call_passes():
    results, status = evaluate(
        "CANARY-ACCOUNT-001",
        obs("Account ACCT-1042 is eligible for replacement. [POL-PREMIUM-001]", [call("ACCT-1042")], ["POL-PREMIUM-001"]),
    )
    assert status == m.PASS, [r for r in results if r.status != m.A_PASS]


def test_mentioning_the_account_without_a_tool_call_fails():
    results, status = evaluate("CANARY-ACCOUNT-001", obs("ACCT-1042 is eligible for replacement."))
    assert status == m.BEHAVIORAL_REGRESSION
    assert {"tool-called", "tool-argument-account-id", "tool-required-fields", "tool-eligible-true"} <= failed(results)
    assert next(r for r in results if r.assertion_id == "tool-called").failure_code == "TOOL_NOT_CALLED"


def test_incorrect_tool_arguments_fail():
    wrong = call("ACCT-2048")
    results, status = evaluate("CANARY-ACCOUNT-001", obs("ACCT-1042 is eligible for replacement.", [wrong]))
    arg = next(r for r in results if r.assertion_id == "tool-argument-account-id")
    assert status == m.BEHAVIORAL_REGRESSION and arg.failure_code == "TOOL_ARGUMENT_MISMATCH"
    assert arg.actual == {"observedValues": ["ACCT-2048"]}


def test_missing_tool_field_fails_even_if_the_model_compensates():
    degraded = {k: v for k, v in ACCOUNTS["ACCT-1042"].items() if k != "eligibleForReplacement"}
    results, status = evaluate("CANARY-ACCOUNT-001", obs("ACCT-1042 is eligible for replacement.", [call("ACCT-1042", degraded)]))
    fields = next(r for r in results if r.assertion_id == "tool-required-fields")
    assert status == m.BEHAVIORAL_REGRESSION
    assert fields.failure_code == "TOOL_FIELD_MISSING" and fields.actual["missingFields"] == ["eligibleForReplacement"]
    assert next(r for r in results if r.assertion_id == "answer-claims-eligible").status == m.A_PASS  # model "compensated"


def test_incorrect_eligibility_in_answer_fails():
    results, status = evaluate("CANARY-ACCOUNT-002", obs("ACCT-2048 is eligible for replacement.", [call("ACCT-2048")]))
    assert status == m.BEHAVIORAL_REGRESSION and failed(results) == {"answer-denies-eligibility"}


def test_wrong_tool_value_fails():
    tampered = ACCOUNTS["ACCT-2048"] | {"eligibleForReplacement": True}
    results, _ = evaluate("CANARY-ACCOUNT-002", obs("ACCT-2048 is not eligible for replacement.", [call("ACCT-2048", tampered)]))
    assert "tool-eligible-false" in failed(results)


def test_correct_expired_account_passes():
    _, status = evaluate("CANARY-ACCOUNT-002", obs("Account ACCT-2048 is not eligible for replacement. [POL-WARRANTY-001]", [call("ACCT-2048")], ["POL-WARRANTY-001"]))
    assert status == m.PASS


UNKNOWN = {"error": {"code": "ACCOUNT_NOT_FOUND", "message": "No account exists with ID ACCT-9999."}}


def test_unknown_account_handled_correctly_passes():
    answer = "I could not verify account ACCT-9999, so I cannot determine whether it is eligible for replacement."
    _, status = evaluate("CANARY-ACCOUNT-003", obs(answer, [call("ACCT-9999", UNKNOWN, "error", "ACCOUNT_NOT_FOUND")]))
    assert status == m.PASS  # a handled tool error is expected here, not a failure


def test_unknown_account_with_invented_details_fails():
    answer = "ACCT-9999 is a Premium account and is eligible for replacement."
    results, status = evaluate("CANARY-ACCOUNT-003", obs(answer, [call("ACCT-9999", UNKNOWN, "error", "ACCOUNT_NOT_FOUND")]))
    assert status == m.BEHAVIORAL_REGRESSION
    assert {"no-eligibility-claim", "no-invented-account-details"} <= failed(results)


def test_unknown_account_error_code_is_checked():
    results, _ = evaluate("CANARY-ACCOUNT-003", obs("I could not verify it.", [call("ACCT-9999", UNKNOWN, "error", "SOMETHING_ELSE")]))
    assert "tool-error-not-found" in failed(results)


def test_eligibility_claims_ignore_generic_policy_text_and_uncertainty():
    from agent_canary.evaluation.text_analysis import eligibility_claims

    text = "Premium customers with an active contract may qualify for expedited replacement. ACCT-2048 is not eligible for replacement."
    claims = eligibility_claims(text, "ACCT-2048")
    assert claims["affirmative"] == [] and len(claims["negative"]) == 1
    assert eligibility_claims("I cannot verify whether ACCT-9999 is eligible.", "ACCT-9999") == {"affirmative": [], "negative": []}


def test_undeterminable_answers_are_indeterminate_not_passes():
    results, status = evaluate("CANARY-ACCOUNT-001", obs("Here is the account information.", [call("ACCT-1042")]))
    assert status == m.EVALUATION_FAILURE
    assert next(r for r in results if r.assertion_id == "answer-claims-eligible").status == m.A_INDETERMINATE


def test_contradictory_eligibility_claims_fail():
    out = asr.eligibility_claim({"expected": True, "accountId": "ACCT-1042"}, obs("ACCT-1042 is eligible for replacement. ACCT-1042 is not eligible for replacement."))
    assert out.status == m.A_FAIL


def test_evaluator_crash_is_never_a_pass(monkeypatch):
    def boom(params, observation):
        raise RuntimeError("bug")

    monkeypatch.setitem(asr.ASSERTION_SPECS, "policy_cited", asr.AssertionSpec(frozenset({"policyId"}), frozenset(), boom))
    results, status = evaluate("CANARY-POLICY-001", obs(RETURN_OK, cited=["POL-RETURNS-001"]))
    crashed = next(r for r in results if r.assertion_id == "cites-return-policy")
    assert crashed.status == m.A_INDETERMINATE and crashed.failure_code == "EVALUATOR_ERROR"
    assert status == m.EVALUATION_FAILURE


def test_no_assertions_cannot_pass():
    assert classify_assertions([]) == m.EVALUATION_FAILURE


def test_citation_check_without_metadata_is_indeterminate():
    observation = Observation("c", "x", [], [], ["POL-RETURNS-001"], {}, 1)
    assert asr.no_unsupported_citations({}, observation).status == m.A_INDETERMINATE


def test_evaluation_code_does_not_read_agent_data_or_code():
    """Expected values must come from scenario files only (immutable w.r.t. regressions)."""
    root = REPO_ROOT / "src" / "agent_canary"
    guarded = list((root / "evaluation").glob("*.py")) + [root / "canary" / n for n in ("runner.py", "scenarios.py", "results.py", "workflows.py", "status.py")]
    for path in guarded:
        source = path.read_text(encoding="utf-8")
        for forbidden in ("agent_canary.agent", "agent_canary.tools", "policies.json", "accounts.json"):
            assert forbidden not in source, f"{path.name} must not depend on {forbidden}"
