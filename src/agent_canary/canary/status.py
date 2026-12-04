"""Behavioral-health status derived from stored canary runs (pure functions, no I/O)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def parse_utc(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%S.%fZ", "%Y-%m-%dT%H:%M:%SZ"):
        try:
            return datetime.strptime(value, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def _finished(summary: dict[str, Any]) -> str | None:
    value = summary.get("completedUtc") or summary.get("timestampUtc")
    return value if isinstance(value, str) else None


def compute_status(
    full: dict[str, Any] | None,
    partial: dict[str, Any] | None,
    now: datetime,
    stale_after_seconds: int,
) -> dict[str, Any]:
    """Combine the latest full run and the latest targeted run into one honest status.

    - No full run: behavioral health is UNKNOWN (never HEALTHY).
    - A result without coverage information (legacy) is never assumed to be a complete run.
    - A stale result is reported as UNKNOWN; the last known value stays visible.
    - A newer targeted run that found a regression is surfaced as DEGRADED.
    """
    status: dict[str, Any] = {
        "apiResponding": True,
        "operationalHealth": "UNKNOWN",
        "behavioralHealth": "UNKNOWN",
        "latestRunId": None,
        "lastExecutionUtc": None,
        "lastRunAgeSeconds": None,
        "stale": False,
        "lastKnownBehavioralHealth": None,
        "lastRunOperationalHealth": None,
        "runKind": None,
        "coverage": None,
        "evidenceSource": None,
        "regressionMode": None,
        "configurationVersion": None,
        "passedScenarios": [],
        "failedScenarios": [],
        "failureClassifications": {},
        "latestPartialRun": None,
        "note": None,
    }
    notes: list[str] = []

    if full is None:
        notes.append("No full canary run has been recorded yet.")
    else:
        finished = _finished(full)
        moment = parse_utc(finished)
        recorded = str(full.get("behavioralHealth", "UNKNOWN"))
        coverage = full.get("coverage") if isinstance(full.get("coverage"), dict) else None
        behavioral = recorded
        if coverage is None:
            behavioral = "UNKNOWN"
            notes.append("The latest result has no coverage information, so it is not treated as a complete run.")
        elif not coverage.get("complete"):
            behavioral = "PARTIAL" if recorded == "HEALTHY" else recorded
        age = int((now - moment).total_seconds()) if moment else None
        stale = age is None or age > stale_after_seconds
        if stale:
            behavioral = "UNKNOWN"
            notes.append("The latest canary result is stale or has no valid timestamp.")
        status.update(
            {
                "operationalHealth": "UNKNOWN" if stale else str(full.get("operationalHealth", "UNKNOWN")),
                "behavioralHealth": behavioral,
                "latestRunId": full.get("runId"),
                "lastExecutionUtc": finished,
                "lastRunAgeSeconds": age,
                "stale": stale,
                "lastKnownBehavioralHealth": recorded if behavioral != recorded else None,
                "lastRunOperationalHealth": full.get("operationalHealth"),
                "runKind": full.get("runKind"),
                "coverage": coverage,
                "evidenceSource": full.get("evidenceSource"),
                "regressionMode": full.get("regressionMode"),
                "configurationVersion": full.get("configurationVersion"),
                "passedScenarios": full.get("passedScenarios", []),
                "failedScenarios": full.get("failedScenarios", []),
                "failureClassifications": full.get("failureClassifications", {}),
            }
        )

    if partial is not None:
        newer = full is None or (_finished(partial) or "") > (_finished(full) or "")
        if newer:
            status["latestPartialRun"] = {
                "runId": partial.get("runId"),
                "completedUtc": _finished(partial),
                "behavioralHealth": partial.get("behavioralHealth"),
                "coverage": partial.get("coverage"),
                "evidenceSource": partial.get("evidenceSource"),
                "regressionMode": partial.get("regressionMode"),
                "failedScenarios": partial.get("failedScenarios", []),
            }
            if partial.get("behavioralHealth") == "DEGRADED":
                status["behavioralHealth"] = "DEGRADED"
                notes.append("A more recent targeted run found a behavioral regression.")

    status["note"] = " ".join(notes) or None
    return status
