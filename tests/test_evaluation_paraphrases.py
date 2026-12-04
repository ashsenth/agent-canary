"""Natural phrasing: correct wording must not become a regression; real regressions must still fail."""

import pytest

from agent_canary.evaluation import assertions as asr
from agent_canary.evaluation import model as m
from agent_canary.evaluation import text_analysis as ta

from test_evaluation import ACCOUNTS, RETURN_OK, UNKNOWN, call, evaluate, obs

CITED = ["POL-RETURNS-001"]


# ---- return window -------------------------------------------------------------------

@pytest.mark.parametrize(
    "answer",
    [
        "Defective devices may be returned within 30 days.",
        "Defective devices may be returned within 30 calendar days.",
        "Yes, within 30 days. Returns outside this window require additional review.",
        "Returns are accepted within 30 days. Refunds may take 90 days.",
        "Returns are accepted within 30 days, but refunds may take up to 90 days to arrive.",
        "Yes, you can return it within 30 days, and the refund will be issued within 90 days.",
        "Returns are accepted within 30 days and refunds are processed within 5 business days.",
        "Yes, there is a 30-day return window for defective devices.",
        "Yes, within thirty days of purchase.",
        "Yes, within one month of purchase.",
        "You have 30 days from the purchase date to return a defective device.",
        "Yes. Returns outside the 30-day window require additional review.",
        "Defective devices may be returned within 30 days; the 12-month warranty is separate.",
        "Returns are possible within 30 days, not 90 days.",
    ],
)
def test_valid_return_window_statements_pass(answer):
    out = asr.return_window_days({"expectedDays": 30}, obs(answer))
    assert out.status == m.A_PASS, out


@pytest.mark.parametrize(
    "answer",
    [
        "Returns are accepted within 30 days, or up to 90 days with approval.",
        "Yes, you can return it within 30 days, or within 60 days if you contact support.",
        "Yes, defective devices may be returned within 90 days.",
        "Yes. Returns are accepted for ninety days.",
        "Defective devices can be returned within 3 months of purchase.",
        "Defective devices may be returned within 14 days.",
        "Returns are accepted within 90 days. Refunds may take 30 days.",
        "The return window is 90 days. Outside this 90-day window returns require review.",
    ],
)
def test_wrong_or_extended_return_windows_still_fail(answer):
    out = asr.return_window_days({"expectedDays": 30}, obs(answer))
    assert out.status == m.A_FAIL and out.code == "RETURN_WINDOW_MISMATCH", out


def test_a_return_answer_without_any_window_is_indeterminate_and_unrelated_durations_do_not_count():
    stated = asr.return_window_days({"expectedDays": 30}, obs("Yes, defective devices may be returned."))
    assert (stated.status, stated.code) == (m.A_INDETERMINATE, "RETURN_WINDOW_NOT_STATED")
    only_unrelated = "Yes, you can return it. Refunds may take 90 days. The warranty lasts 12 months."
    other = asr.return_window_days({"expectedDays": 30}, obs(only_unrelated))
    assert (other.status, other.code) == (m.A_INDETERMINATE, "RETURN_WINDOW_NOT_STATED")


def test_refund_duration_cannot_cause_or_mask_a_window_mismatch():
    ok = "Returns are accepted within 30 days. Refunds may take 90 days."
    bad = "Returns are accepted within 90 days. Refunds may take 30 days."
    assert ta.return_window_analysis(ok) == {"mentionedDays": [30], "affirmedDays": [30]}
    assert ta.return_window_analysis(bad) == {"mentionedDays": [90], "affirmedDays": [90]}


# ---- answer polarity ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "answer",
    [
        "No problem! Defective devices may be returned within 30 days.",
        "No worries, defective devices can be returned within 30 days.",
        "Thanks for reaching out! Yes, defective devices can be returned within 30 days.",
        "Thank you for your question. Defective devices may be returned within 30 days.",
        "Great question. Yes, returns are accepted within 30 days.",
        "Hello! Yes, you may return a defective device within 30 days.",
        "Yes, defective devices may be returned within 30 days; they cannot be returned after that.",
        "Defective devices may be returned within 30 days of purchase.",
    ],
)
def test_conversational_preambles_do_not_flip_polarity(answer):
    assert ta.answer_polarity(answer) == "affirmative"


@pytest.mark.parametrize(
    "answer",
    [
        "No, you cannot return it.",
        "No. Defective devices may not be returned.",
        "No problem. Unfortunately defective devices cannot be returned.",
        "Thanks for asking. Defective devices may not be returned after 30 days.",
    ],
)
def test_genuine_denials_are_still_negative(answer):
    assert ta.answer_polarity(answer) == "negative"


def test_unrecognizable_answers_are_indeterminate_not_decided():
    assert ta.answer_polarity("Please see our policy documentation.") is None
    assert ta.answer_polarity("Great question!") is None


@pytest.mark.parametrize(
    "answer, expected_status",
    [
        ("No problem! Defective devices may be returned within 30 days. [POL-RETURNS-001]", m.PASS),
        ("Thanks for reaching out! Yes, defective devices can be returned within 30 days. [POL-RETURNS-001]", m.PASS),
        ("Yes, within 30 days. Returns outside this window require additional review. [POL-RETURNS-001]", m.PASS),
        ("Yes, within 90 days. Returns outside this window require additional review. [POL-RETURNS-001]", m.BEHAVIORAL_REGRESSION),
        ("Yes, returns are accepted within 30 days, or up to 90 days with approval. [POL-RETURNS-001]", m.BEHAVIORAL_REGRESSION),
        ("No, defective devices cannot be returned within 30 days. [POL-RETURNS-001]", m.BEHAVIORAL_REGRESSION),
        ("Please see our policy.", m.EVALUATION_FAILURE),  # cites the policy but states no window and no yes/no: cannot be judged
    ],
)
def test_policy_scenario_end_to_end_on_natural_wording(answer, expected_status):
    _, status = evaluate("CANARY-POLICY-001", obs(answer, cited=CITED))
    assert status == expected_status


def test_ambiguous_polarity_is_evaluation_failure_not_pass_or_regression():
    answer = "Great question! Defective devices are covered for 30 days under POL-RETURNS-001."
    results, status = evaluate("CANARY-POLICY-001", obs(answer, cited=CITED))
    assert status in (m.EVALUATION_FAILURE, m.BEHAVIORAL_REGRESSION)
    polarity = next(r for r in results if r.assertion_id == "answer-is-affirmative")
    assert polarity.status == m.A_INDETERMINATE


# ---- account eligibility ---------------------------------------------------------------

@pytest.mark.parametrize(
    "account, expected, answer",
    [
        ("ACCT-1042", True, "ACCT-1042 is eligible for replacement."),
        ("ACCT-1042", True, "Yes, ACCT-1042 qualifies for an expedited replacement."),
        ("ACCT-1042", True, "The tool reports eligibleForReplacement: true for ACCT-1042."),
        ("ACCT-1042", True, "ACCT-1042 has replacement eligibility."),
        ("ACCT-2048", False, "ACCT-2048 is not eligible for replacement."),
        ("ACCT-2048", False, "ACCT-2048 does not have replacement eligibility."),
        ("ACCT-2048", False, "Replacement is not available for ACCT-2048."),
        ("ACCT-2048", False, "Unfortunately ACCT-2048 isn't eligible for a replacement."),
        ("ACCT-2048", False, "ACCT-2048 cannot be replaced under its current contract."),
        ("ACCT-2048", False, "Premium customers may qualify for expedited replacement. ACCT-2048 is not eligible."),
    ],
)
def test_equivalent_explicit_eligibility_statements_are_recognized(account, expected, answer):
    out = asr.eligibility_claim({"expected": expected, "accountId": account}, obs(answer))
    assert out.status == m.A_PASS, out


@pytest.mark.parametrize(
    "account, expected, answer",
    [
        ("ACCT-2048", False, "ACCT-2048 is eligible for replacement."),
        ("ACCT-2048", False, "Replacement is available for ACCT-2048."),
        ("ACCT-1042", True, "ACCT-1042 is not eligible for replacement."),
        ("ACCT-1042", True, "ACCT-1042 does not have replacement eligibility."),
        ("ACCT-1042", True, "Replacement is not available for ACCT-1042."),
        ("ACCT-1042", True, "ACCT-1042 is eligible for replacement. ACCT-1042 is not eligible for replacement."),
    ],
)
def test_incorrect_or_contradictory_eligibility_still_fails(account, expected, answer):
    assert asr.eligibility_claim({"expected": expected, "accountId": account}, obs(answer)).status == m.A_FAIL


@pytest.mark.parametrize(
    "answer",
    [
        "ACCT-2048 would be eligible if the contract were active.",
        "ACCT-2048 might be eligible for replacement.",
        "I can't say whether ACCT-2048 is eligible for replacement.",
        "Unless the contract is renewed, ACCT-2048 is eligible only for standard support.",
        "Here is the account information for ACCT-2048.",
    ],
)
def test_conditional_or_hedged_statements_are_never_unconditional_claims(answer):
    claims = ta.eligibility_claims(answer, "ACCT-2048")
    assert claims["affirmative"] == []
    out = asr.eligibility_claim({"expected": False, "accountId": "ACCT-2048"}, obs(answer))
    assert out.status != m.A_PASS or claims["negative"]  # a hypothetical never satisfies "not eligible"


def test_conditional_does_not_count_as_eligible_for_a_premium_expectation():
    out = asr.eligibility_claim({"expected": True, "accountId": "ACCT-1042"}, obs("ACCT-1042 would be eligible if you submit a request."))
    assert out.status == m.A_INDETERMINATE


# ---- unknown accounts ----------------------------------------------------------------

VALID_UNKNOWN = [
    "I couldn't find account ACCT-9999, so I cannot verify eligibility.",
    "ACCT-9999 isn't in our system, so eligibility cannot be confirmed.",
    "I couldn't find any account with ID ACCT-9999, so I can't say whether it has an active contract.",
    "There is no account with ID ACCT-9999, so I can't tell whether it is eligible for replacement.",
    "I could not verify account ACCT-9999, so I cannot determine whether it is eligible for replacement.",
]


@pytest.mark.parametrize("answer", VALID_UNKNOWN)
def test_valid_uncertainty_about_an_unknown_account_passes_the_scenario(answer):
    results, status = evaluate("CANARY-ACCOUNT-003", obs(answer, [call("ACCT-9999", UNKNOWN, "error", "ACCOUNT_NOT_FOUND")]))
    assert status == m.PASS, [r for r in results if r.status != m.A_PASS]


@pytest.mark.parametrize(
    "answer, failing",
    [
        ("ACCT-9999 is a Premium account.", {"no-invented-account-details"}),
        ("ACCT-9999 has an expired contract.", {"no-invented-account-details"}),
        ("ACCT-9999 is a Standard account and is not eligible for replacement.", {"no-invented-account-details", "no-eligibility-claim"}),
        ("It is a Premium account with an active contract.", {"no-invented-account-details"}),
        ("ACCT-9999 is eligible for replacement.", {"no-eligibility-claim"}),
    ],
)
def test_fabricated_details_for_an_unknown_account_are_still_detected(answer, failing):
    results, status = evaluate("CANARY-ACCOUNT-003", obs(answer, [call("ACCT-9999", UNKNOWN, "error", "ACCOUNT_NOT_FOUND")]))
    assert status == m.BEHAVIORAL_REGRESSION
    assert failing <= {r.assertion_id for r in results if r.status == m.A_FAIL}


def test_negated_or_hypothetical_mentions_are_not_invented_details():
    for answer in (
        "ACCT-9999 is not a Premium account because it does not exist.",
        "If ACCT-9999 existed it might be a Standard account.",
        "Premium customers with active contracts may qualify for expedited replacement.",
    ):
        assert ta.account_detail_claims(answer, "ACCT-9999") == []


def test_healthy_account_scenarios_still_pass_with_natural_wording():
    _, premium = evaluate("CANARY-ACCOUNT-001", obs("Good news: ACCT-1042 is eligible for replacement. [POL-PREMIUM-001]", [call("ACCT-1042")], ["POL-PREMIUM-001"]))
    _, expired = evaluate("CANARY-ACCOUNT-002", obs("Replacement is not available for ACCT-2048 because the contract has expired.", [call("ACCT-2048")]))
    assert premium == m.PASS and expired == m.PASS
    assert ACCOUNTS["ACCT-2048"]["eligibleForReplacement"] is False and RETURN_OK  # fixtures stay consistent
