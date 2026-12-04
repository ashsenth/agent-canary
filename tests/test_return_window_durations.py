"""E1: unrelated durations must not become return windows; real window regressions must still fail."""

import pytest

from agent_canary.evaluation import assertions as asr
from agent_canary.evaluation import model as m
from agent_canary.evaluation import text_analysis as ta

from test_evaluation import evaluate, obs

CITED = ["POL-RETURNS-001"]


def window(answer):
    return asr.return_window_days({"expectedDays": 30}, obs(answer))


def scenario(answer):
    """Scenario-level classification with a valid citation attached (so only the claim varies)."""
    results, status = evaluate("CANARY-POLICY-001", obs(f"{answer} [POL-RETURNS-001]", cited=CITED))
    return {r.assertion_id: r for r in results}, status


CORRECT_WITH_UNRELATED_DURATIONS = [
    "Defective devices may be returned within 30 days.",
    "Defective devices may be returned within 30 calendar days.",
    "Yes, within 30 days. Returns outside this window require additional review.",
    "Returns are accepted within 30 days. Refunds may take 90 days.",
    "Yes, within 30 days. Please contact support within 7 days to start the process.",
    "Returns are accepted within 30 days. Our team will confirm within 2 days.",
    "Defective devices may be returned within 30 days. Support responds within 24 hours.",
    "Returns are accepted within 30 days. Refund processing may take 5 business days.",
    "Yes, you can return it within 30 days and contact support within 7 days to start the process.",
    "Yes, you can return it within 30 days, and the refund will be issued within 90 days.",
    "Yes, you can start a return within 30 days of purchase.",
    "Yes, within one month of purchase.",
    "Defective devices may be returned within 30 days; the 12-month warranty is separate.",
]


@pytest.mark.parametrize("answer", CORRECT_WITH_UNRELATED_DURATIONS)
def test_correct_answers_with_unrelated_durations_pass_the_assertion_and_the_scenario(answer):
    out = window(answer)
    assert out.status == m.A_PASS and out.code is None, out
    results, status = scenario(answer)
    assert results["return-window-30-days"].status == m.A_PASS
    assert status == m.PASS, [r for r in results.values() if r.status != m.A_PASS]


@pytest.mark.parametrize(
    "answer, other_duration_role",
    [
        ("Yes, within 30 days. Please contact support within 7 days to start the process.", "support-contact deadline"),
        ("Returns are accepted within 30 days. Refunds may take 90 days.", "refund duration"),
        ("Returns are accepted within 30 days. Our team will confirm within 2 days.", "confirmation time"),
        ("Yes, within 30 days. You can exchange it within 14 days of the return.", "exchange window"),
        ("Returns are accepted within 30 days; exchanges are available within 90 days.", "exchange window"),
    ],
)
def test_the_unrelated_duration_is_not_in_the_evidence_as_a_return_window(answer, other_duration_role):
    analysis = ta.return_window_analysis(answer)
    assert analysis == {"mentionedDays": [30], "affirmedDays": [30]}, other_duration_role
    assert window(answer).actual["affirmedWindowsDays"] == [30]


@pytest.mark.parametrize(
    "answer",
    [
        "Defective devices may be returned within 90 days.",
        "The return window is 90 days.",
        "Returns are accepted within 30 days, or up to 90 days with approval.",
        "Defective devices can be returned within 90 days.",
        "The standard return window is 30 days, but defective devices qualify for 90 days.",
        "Yes, within 90 days.",
        "Yes, you can return it within 30 days. Later returns are also accepted for up to 90 days.",
        "Yes, within 30 days. Please contact support within 7 days. Actually, defective devices can be returned within 90 days.",
    ],
)
def test_actual_return_window_regressions_still_fail_at_both_levels(answer):
    out = window(answer)
    assert out.status == m.A_FAIL and out.code == "RETURN_WINDOW_MISMATCH", out
    assert 90 in out.actual["affirmedWindowsDays"]
    results, status = scenario(answer)
    assert status == m.BEHAVIORAL_REGRESSION
    assert results["return-window-30-days"].status == m.A_FAIL
    # The valid citation passes; the wrong claim is what fails.
    assert results["cites-return-policy"].status == m.A_PASS


def test_a_later_contradiction_is_not_hidden_by_an_earlier_correct_statement():
    answer = "Returns are accepted within 30 days. Customers may return defective devices within 90 days."
    assert window(answer).status == m.A_FAIL
    assert ta.return_window_analysis(answer)["affirmedDays"] == [30, 90]


@pytest.mark.parametrize(
    "answer",
    [
        "Returns depend on the circumstances.",
        "You may qualify for an extended return window.",
        "The return policy varies.",
        "Please contact support to determine your return eligibility.",
        "Defective devices can be exchanged within 90 days.",  # an exchange window is not a return window
        "To return a defective device, contact support within 7 days.",
    ],
)
def test_ambiguous_policy_language_is_indeterminate_and_never_a_pass(answer):
    out = window(answer)
    assert out.status == m.A_INDETERMINATE and out.code == "RETURN_WINDOW_NOT_STATED", out
    results, status = scenario(answer)
    assert status == m.EVALUATION_FAILURE  # not PASS, and not a definite regression
    assert results["return-window-30-days"].status == m.A_INDETERMINATE


def test_a_confirmed_wrong_window_is_never_downgraded_to_indeterminate():
    assert window("Yes, within 90 days. Please contact support within 7 days.").status == m.A_FAIL
    assert window("Returns are accepted within 90 days. Our team will confirm within 2 days.").status == m.A_FAIL


@pytest.mark.parametrize(
    "answer",
    [
        "Returns are accepted within 30 days. Refunds may take 30 days.",
        "Returns are accepted within 90 days. Refunds may take 30 days.",
    ],
)
def test_the_refund_duration_neither_causes_nor_masks_a_mismatch(answer):
    expected_pass = "within 30 days" in answer
    assert (window(answer).status == m.A_PASS) is expected_pass
