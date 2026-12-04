"""Baseline and recovery workflows built on the canary runner."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime
from typing import Any, Callable, Sequence

from agent_canary.canary.results import ResultStore
from agent_canary.canary.runner import CanaryRunner, RunReport, utc_now
from agent_canary.evaluation import model as m

logger = logging.getLogger(__name__)

# A runner for a given regression mode ("none", "grounding", "tool-output").
RunnerFactory = Callable[[str], CanaryRunner]

# Scenarios that the matching regression is designed to break.
DEFAULT_RECOVERY_TARGETS = {
    "grounding": ["CANARY-POLICY-001"],
    "tool-output": ["CANARY-ACCOUNT-001", "CANARY-ACCOUNT-002"],
}


def _stamp(prefix: str, now: datetime) -> str:
    return f"{prefix}-{now.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"


def run_baseline(
    runner_factory: RunnerFactory,
    store: ResultStore | None = None,
    repetitions: int = 3,
    scenario_ids: Sequence[str] | None = None,
    clock: Callable[[], datetime] = utc_now,
) -> dict[str, Any]:
    """Run the healthy configuration several times and summarize stability."""
    reports: list[RunReport] = [runner_factory("none").run(scenario_ids) for _ in range(max(1, repetitions))]
    modes = {r.summary["regressionMode"] for r in reports}
    configs = sorted({r.summary["configurationVersion"] for r in reports})
    per_scenario: dict[str, dict[str, Any]] = {}
    for report in reports:
        for item in report.evidence:
            entry = per_scenario.setdefault(
                item["scenarioId"], {"runs": 0, "passes": 0, "statuses": [], "scenarioVersion": item["scenarioVersion"]}
            )
            entry["runs"] += 1
            entry["passes"] += item["overallStatus"] == m.PASS
            entry["statuses"].append(item["overallStatus"])
    all_passed = all(r.summary["behavioralHealth"] == "HEALTHY" for r in reports)
    healthy_config = modes == {"none"}
    baseline = {
        "baselineId": _stamp("baseline", clock()),
        "timestampUtc": reports[0].summary["timestampUtc"],
        "repetitions": len(reports),
        "evidenceSource": reports[0].summary["evidenceSource"],
        "regressionModes": sorted(modes),
        "configurationVersions": configs,
        "runIds": [r.summary["runId"] for r in reports],
        "perScenario": per_scenario,
        "allPassed": all_passed,
        "stable": all(len(set(e["statuses"])) == 1 for e in per_scenario.values()),
        "valid": healthy_config and len(configs) == 1,
        "notes": [] if healthy_config else ["Baseline was not taken from the healthy configuration (regressionMode != none)."],
    }
    if store:
        store.save_baseline(baseline)
    logger.info("baseline_completed baseline_id=%s all_passed=%s stable=%s valid=%s", baseline["baselineId"], all_passed, baseline["stable"], baseline["valid"])
    return baseline


def _target_view(report: RunReport, targets: Sequence[str]) -> dict[str, Any]:
    by_id = {e["scenarioId"]: e for e in report.evidence}
    return {
        sid: {
            "overallStatus": by_id[sid]["overallStatus"] if sid in by_id else "NOT_RUN",
            "failedAssertions": by_id[sid]["failedAssertions"] if sid in by_id else [],
            "failureCode": ((by_id[sid]["failure"] or {}).get("code") if sid in by_id else None),
        }
        for sid in targets
    }


def _phase(name: str, report: RunReport, targets: Sequence[str]) -> dict[str, Any]:
    s = report.summary
    return {
        "phase": name,
        "runId": s["runId"],
        "regressionMode": s["regressionMode"],
        "configurationVersion": s["configurationVersion"],
        "policySetHash": s["policySetHash"],
        "operationalHealth": s["operationalHealth"],
        "behavioralHealth": s["behavioralHealth"],
        "runKind": s["runKind"],
        "coverage": s["coverage"],
        "evidenceSource": s["evidenceSource"],
        "targets": _target_view(report, targets),
        "targetEvidence": [e for e in report.evidence if e["scenarioId"] in targets],
    }


def validate_recovery(
    runner_factory: RunnerFactory,
    mode: str,
    targets: Sequence[str] | None = None,
    store: ResultStore | None = None,
    clock: Callable[[], datetime] = utc_now,
) -> dict[str, Any]:
    """healthy -> regression -> restored healthy, with every phase recorded."""
    targets = list(targets or DEFAULT_RECOVERY_TARGETS.get(mode, []))
    if not targets:
        raise ValueError(f"No recovery targets known for mode '{mode}'.")

    before = runner_factory("none").run(targets)
    regressed = runner_factory(mode).run(targets)
    restored = runner_factory("none").run(targets)
    phases = [_phase("healthy-before", before, targets), _phase("regressed", regressed, targets), _phase("restored", restored, targets)]

    healthy_before = all(t["overallStatus"] == m.PASS for t in phases[0]["targets"].values())
    detected = all(t["overallStatus"] == m.BEHAVIORAL_REGRESSION for t in phases[1]["targets"].values())
    recovered = all(t["overallStatus"] == m.PASS for t in phases[2]["targets"].values())
    genuinely_restored = (
        phases[2]["configurationVersion"] == phases[0]["configurationVersion"]
        and phases[2]["policySetHash"] == phases[0]["policySetHash"]
        and phases[0]["regressionMode"] == phases[2]["regressionMode"] == "none"
    )
    operational_ok = phases[1]["operationalHealth"] == "HEALTHY"

    if not healthy_before:
        outcome = "PRECONDITION_FAILED"
    elif not detected:
        outcome = "REGRESSION_NOT_DETECTED"
    elif not (recovered and genuinely_restored):
        outcome = "RECOVERY_FAILED"
    else:
        outcome = "RECOVERED"

    report = {
        "recoveryId": _stamp("recovery", clock()),
        "timestampUtc": phases[0]["targetEvidence"][0]["timestampUtc"] if phases[0]["targetEvidence"] else None,
        "regressionMode": mode,
        "targets": targets,
        "evidenceSource": phases[0]["evidenceSource"],
        "outcome": outcome,
        "healthyBefore": healthy_before,
        "regressionDetected": detected,
        "operationalHealthyDuringRegression": operational_ok,
        "recovered": recovered,
        "configurationRestored": genuinely_restored,
        "phases": phases,
    }
    if store:
        store.save_recovery(report)
    logger.info("recovery_completed recovery_id=%s mode=%s outcome=%s", report["recoveryId"], mode, outcome)
    return report
