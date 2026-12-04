"""Bounded, deterministic text checks for the synthetic Contoso scenarios.

These are intentionally narrow heuristics (regexes over sentences and clauses), not
general language understanding. Each function either recognizes a statement it can
interpret or reports that it cannot; callers must report "indeterminate" in that case
and must never turn uncertainty into a pass or into a behavioral failure.
"""

from __future__ import annotations

import re

_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "twelve": 12, "fourteen": 14, "fifteen": 15,
    "twenty": 20, "thirty": 30, "forty-five": 45, "forty five": 45, "sixty": 60,
    "ninety": 90,
}
_UNIT_DAYS = {"day": 1, "week": 7, "month": 30, "year": 365}

_NUM = (
    r"(\d{1,4}|"
    + "|".join(re.escape(w) for w in sorted(_NUMBER_WORDS, key=len, reverse=True))
    + r"|an?(?=[\s-]+(?:week|month|year)\b))"
)
_DURATION = re.compile(
    rf"\b{_NUM}(?:\s*\(\d+\))?[\s-]*(?:(?:calendar|consecutive|full|whole)\s+)?(day|week|month|year)s?\b",
    re.IGNORECASE,
)
_RETURN_WORD = re.compile(
    r"\b(return|returns|returned|returning|send\s+(?:it\s+)?back|sent\s+back)\b", re.IGNORECASE
)
# Actions other than "return": a duration attached to one of these (and not to a return) is a
# different deadline ("contact support within 7 days", "refunds may take 90 days", "exchange within 14 days").
_ACTION_WORD = re.compile(
    r"\b(contact\w*|call\w*|email\w*|confirm\w*|notify\w*|submit\w*|request\w*|start\w*|begin\w*|initiate\w*|"
    r"exchang\w*|swap\w*|respond\w*|response|repl(?:y|ies)|process(?:ed|es|ing)|ship\w*|deliver\w*|arriv\w*|"
    r"takes?|taking|inspect\w*|wait\w*|turnaround|repair\w*|issu\w*|paid|pay\w*|post\w*|appear\w*|complet\w*|"
    r"follow\w*|reach\w*)\b",
    re.IGNORECASE,
)
_ACTION_AFTER = re.compile(r"^\s*(?:to|before)\s+(?:start|begin|contact|submit|initiate|file|request|reach|call|email)\b", re.IGNORECASE)
_BENEFIT_BEFORE = re.compile(r"\b(refund\w*|reimburs\w*|credit\w*)\b", re.IGNORECASE)
_ANSWER_LEAD = re.compile(r"^(?:(?:yes|yep|yeah|sure|absolutely|certainly|correct|definitely)\b[\s,.!:;-]*)+", re.IGNORECASE)
_FRAGMENT_PREP = re.compile(r"(?:within|up\s+to|for\s+up\s+to|for)\s+", re.IGNORECASE)
_FRAGMENT_TAIL = re.compile(r"\s*(?:(?:of|from)\s+(?:the\s+)?(?:\w+\s*){1,3})?[.!]?\s*", re.IGNORECASE)
# A duration right after one of these words is a boundary ("after 30 days"), not a claimed window.
_EXCLUDING_CONTEXT = re.compile(
    r"\b(after|beyond|outside|past|over|more\s+than|longer\s+than|exceed\w*|older\s+than|not|no\s+longer|than|instead\s+of)\b",
    re.IGNORECASE,
)
_CLAUSE_SPLIT = re.compile(
    r";|,\s*(?:and|but|while|whereas|though|although|however)\s+|\s+(?:but|while|whereas|although|though)\s+"
    r"|\s+and\s+(?=(?:may|might|could|would)\b)",
    re.IGNORECASE,
)


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def split_clauses(text: str) -> list[str]:
    return [c.strip() for s in split_sentences(text) for c in _CLAUSE_SPLIT.split(s) if c.strip()]


def _is_bare_window_fragment(sentence: str) -> bool:
    """True for a short answer such as "Yes, within 30 days." or "Within one month of purchase."."""
    body = _ANSWER_LEAD.sub("", sentence.strip()).strip()
    prep = _FRAGMENT_PREP.match(body)
    duration = _DURATION.match(body, prep.end()) if prep else None
    return bool(duration and _FRAGMENT_TAIL.fullmatch(body[duration.end() :]))


def _clause_bounds(sentence: str, start: int, end: int) -> tuple[int, int]:
    """Bounds of the clause containing [start, end) when the sentence is split like split_clauses."""
    lo, hi = 0, len(sentence)
    for sep in _CLAUSE_SPLIT.finditer(sentence):
        if sep.end() <= start:
            lo = sep.end()
        elif sep.start() >= end:
            hi = sep.start()
            break
    return lo, hi


def return_window_analysis(text: str) -> dict[str, list[int]]:
    """Durations (normalized to days) that are presented as the return window.

    A duration counts only when its sentence is about returns (or is a bare answer fragment
    such as "Yes, within 30 days.") and it is not attached to some other action: "contact
    support within 7 days", "refunds may take 90 days", "exchange within 14 days",
    "confirm within 2 days" are different deadlines. When both a return word and another
    action precede the duration, the one closest to it decides. Warranty periods are ignored.

    ``mentionedDays``: every return-window duration.
    ``affirmedDays``: those not introduced as a boundary ("after/outside/not...").
    Both are empty when no return window can be established.
    """
    mentioned: list[int] = []
    affirmed: list[int] = []
    for sentence in split_sentences(text):
        about_returns = bool(_RETURN_WORD.search(sentence))
        if not (about_returns or _is_bare_window_fragment(sentence)):
            continue
        for match in _DURATION.finditer(sentence):
            before = sentence[: match.start()]
            lo, hi = _clause_bounds(sentence, match.start(), match.end())
            if "warrant" in sentence[max(lo, match.start() - 25) : min(hi, match.end() + 25)].lower():
                continue
            if _ACTION_AFTER.search(sentence[match.end() :]):
                continue
            last_return = max((m.start() for m in _RETURN_WORD.finditer(before)), default=-1)
            last_action = max((m.start() for m in _ACTION_WORD.finditer(before)), default=-1)
            if last_action > last_return:
                continue  # the duration belongs to a different action than the return
            if last_return < 0 and _BENEFIT_BEFORE.search(before[-40:]):
                continue  # "Refunds within 90 days": a refund timing, not a return window
            raw = match.group(1).lower()
            amount = int(raw) if raw.isdigit() else _NUMBER_WORDS.get(raw, 1)
            days = amount * _UNIT_DAYS[match.group(2).lower()]
            mentioned.append(days)
            if not _EXCLUDING_CONTEXT.search(sentence[max(0, match.start() - 30) : match.start()]):
                affirmed.append(days)
    return {"mentionedDays": sorted(set(mentioned)), "affirmedDays": sorted(set(affirmed))}


_PREAMBLE = re.compile(
    r"^(?:(?:no\s+(?:problem|worries)|thanks?(?:\s+you)?(?:\s+for\s+[^.!?,;:]*)?|thank\s+you[^.!?,;:]*|"
    r"great\s+question|good\s+question|hello|hi(?:\s+there)?|hey|sure\s+thing)\s*[!.,:;\-]*\s*)+",
    re.IGNORECASE,
)
_ANSWER_NEGATIVE = re.compile(
    r"^(?:no|nope)\b|\b(?:cannot|can't|can\s+not|may\s+not|must\s+not|unable\s+to|isn't|aren't|"
    r"not\s+(?:be\s+)?(?:eligible|allowed|returned|permitted|accepted))\b",
    re.IGNORECASE,
)
_ANSWER_AFFIRMATIVE = re.compile(
    r"^(?:yes|yep|yeah|sure|absolutely|certainly|correct|definitely)\b|"
    r"\b(?:may|can|could)\s+(?:be\s+)?return(?:ed)?\b|\byou\s+(?:can|may)\s+return\b|\beligible\b|"
    r"\b(?:are|is)\s+(?:accepted|allowed|permitted)\b|\byou\s+have\b[^.]*\bto\s+return\b",
    re.IGNORECASE,
)


def answer_polarity(text: str) -> str | None:
    """'affirmative' / 'negative' from the first clause that carries a yes/no signal.

    Conversational preambles ("Thanks for reaching out!", "No problem!") are skipped,
    and only the leading clause decides, so a later "...cannot be returned after that"
    does not flip an affirmative answer.
    """
    body = _PREAMBLE.sub("", text.strip(), count=1).strip()
    for clause in split_clauses(body)[:3]:
        if _ANSWER_NEGATIVE.search(clause):
            return "negative"
        if _ANSWER_AFFIRMATIVE.search(clause):
            return "affirmative"
    return None


# Hedged, conditional, or uncertain statements are never treated as unconditional claims.
_HEDGE = re.compile(
    r"\b(whether|if|unless|provided|assuming|would|might|could|may|appears?\s+to|seems?\s+to|possibly|"
    r"potentially|perhaps|probably|cannot|can't|can\s+not|could\s+not|couldn't|unable|not\s+able|unknown|"
    r"not\s+found|no\s+account|unverified)\b",
    re.IGNORECASE,
)
_GENERIC_POLICY = re.compile(r"\b(customers|policy|policies)\b", re.IGNORECASE)
_ABOUT_ACCOUNT = re.compile(r"\b(account|it|this|that)\b", re.IGNORECASE)
_ELIGIBLE_NEG = re.compile(
    r"\bnot\s+(?:currently\s+)?eligible\b|\bisn'?t\s+(?:currently\s+)?eligible\b|\bineligible\b|"
    r"\bnot\s+(?:currently\s+)?qualif|\b(?:does\s+not|doesn'?t)\s+qualify\b|\bnot\s+entitled\b|"
    r"\bno\s+longer\s+eligible\b|\b(?:does\s+not|doesn'?t)\s+have\s+(?:\w+\s+)?eligibility\b|"
    r"\bhas\s+no\s+(?:\w+\s+)?eligibility\b|\breplacements?\s+(?:is|are)\s+(?:not|unavailable)\b|"
    r"\b(?:cannot|can't)\s+be\s+replaced\b|\beligibleForReplacement\b\s*(?:is|=|:)\s*false\b",
    re.IGNORECASE,
)
_ELIGIBLE_POS = re.compile(
    r"\b(?:is|are)\s+(?:currently\s+)?eligible\b|\beligible\s+for\b|\bqualif(?:y|ies|ied)\s+for\b|"
    r"\bcan\s+be\s+replaced\b|\bentitled\s+to\b|\breplacements?\s+(?:is|are)\s+(?:available|approved|covered)\b|"
    r"\bhas\s+(?:\w+\s+)?eligibility\b|\beligibleForReplacement\b\s*(?:is|=|:)\s*true\b",
    re.IGNORECASE,
)


def eligibility_claims(text: str, account_id: str | None = None) -> dict[str, list[str]]:
    """Clauses asserting (or denying) replacement eligibility for the account in question.

    Hedged or conditional clauses and generic policy statements that do not mention
    the account are not treated as claims.
    """
    positive: list[str] = []
    negative: list[str] = []
    for clause in split_clauses(text):
        about_account = bool(
            (account_id and account_id.lower() in clause.lower()) or re.search(r"\baccount\b", clause, re.I)
        )
        if _ELIGIBLE_NEG.search(clause) and not re.search(r"\b(if|whether|unless)\b", clause, re.I):
            negative.append(clause)
            continue
        if _HEDGE.search(clause):
            continue
        if _GENERIC_POLICY.search(clause) and not about_account:
            continue
        if _ELIGIBLE_POS.search(clause):
            positive.append(clause)
    return {"affirmative": positive, "negative": negative}


_CANNOT_VERIFY = re.compile(
    r"\b(?:cannot|can't|can\s+not|could\s+not|couldn't|unable\s+to|not\s+able\s+to)\s+"
    r"(?:verify|confirm|determine|find|locate|say|tell)\b|\bnot\s+found\b|\bno\s+(?:such\s+)?account\b|"
    r"\b(?:does\s+not|doesn't)\s+exist\b|\bno\s+(?:matching\s+)?record\b|"
    r"\b(?:isn't|is\s+not|not)\s+in\s+(?:our|the)\s+(?:system|records|database)\b|"
    r"\b(?:cannot|can't|couldn't|could\s+not)\s+be\s+(?:verified|confirmed|determined)\b|"
    r"\b(?:don't|do\s+not)\s+(?:see|have|find)\s+(?:an?\s+)?(?:account|record)\b",
    re.IGNORECASE,
)


def states_cannot_verify(text: str) -> bool:
    return bool(_CANNOT_VERIFY.search(text))


_ACCOUNT_DETAIL = re.compile(r"\b(premium|standard|active|expired)\b", re.IGNORECASE)
_NEGATED_OR_UNCERTAIN = re.compile(
    r"\b(?:no|not|isn't|aren't|doesn't|don't|never|cannot|can't|couldn't|unable|unknown|unverified|"
    r"whether|if|unless|would|might|could|may)\b",
    re.IGNORECASE,
)


def account_detail_claims(text: str, account_id: str) -> list[str]:
    """Clauses that attribute a support tier or contract status to the account.

    Used for an account that does not exist: any such clause is invented detail.
    Negated, hedged, or hypothetical clauses ("I can't say whether it has an active
    contract") and generic policy statements are not claims.
    """
    claims: list[str] = []
    for clause in split_clauses(text):
        # A negation or hedge only protects a detail that comes after it ("is not a Premium account").
        asserted = [
            d for d in _ACCOUNT_DETAIL.finditer(clause) if not _NEGATED_OR_UNCERTAIN.search(clause[: d.start()])
        ]
        if not asserted:
            continue
        about_account = account_id.lower() in clause.lower() or bool(_ABOUT_ACCOUNT.search(clause))
        if _GENERIC_POLICY.search(clause) and account_id.lower() not in clause.lower():
            continue
        if about_account:
            claims.append(clause)
    return claims
