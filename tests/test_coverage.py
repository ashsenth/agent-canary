"""Explicit scenario coverage, full vs partial health, canonical-latest protection, freshness."""

import json
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from agent_canary.api.app import clock_provider, create_app, results_store_provider
from agent_canary.canary.offline import build_offline_runner
from agent_canary.canary.results import ResultStore
from agent_canary.canary.status import compute_status
from agent_canary.canary.workflows import validate_recovery

NOW = datetime(2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc)
FRESH = "2026-12-04T11:59:00.000Z"


def summary(health="HEALTHY", *, complete=True, finished=FRESH, coverage=True, **extra):
    data = {
        "runId": f"run-{finished[:10]}-{health[:3]}{int(complete)}",
        "timestampUtc": finished,
        "completedUtc": finished,
        "behavioralHealth": health,
        "operationalHealth": "HEALTHY",
        "evidenceSource": "MOCKED",
        "regressionMode": "none",
        "configurationVersion": "cfg-x",
        "passedScenarios": ["A"],
        "failedScenarios": [],
        "failureClassifications": {},
        "runKind": "FULL" if complete else "PARTIAL",
    }
    if coverage:
        data["coverage"] = {"enabledScenarios": ["A", "B"], "executedScenarios": ["A", "B"] if complete else ["A"],
                            "missingScenarios": [] if complete else ["B"], "complete": complete}
    data.update(extra)
    return data


# ---- runner coverage ------------------------------------------------------------------

def test_full_successful_run_is_healthy_with_complete_coverage():
    s = build_offline_runner("none").run().summary
    assert s["behavioralHealth"] == "HEALTHY" and s["runKind"] == "FULL"
    assert s["coverage"]["complete"] and s["coverage"]["missingScenarios"] == []
    assert len(s["coverage"]["enabledScenarios"]) == len(s["coverage"]["executedScenarios"]) == 4


def test_successful_subset_is_partial_never_healthy():
    s = build_offline_runner("none").run(["CANARY-ACCOUNT-003"]).summary
    assert s["behavioralHealth"] == "PARTIAL" and s["runKind"] == "PARTIAL"
    assert s["coverage"]["complete"] is False
    assert s["coverage"]["executedScenarios"] == ["CANARY-ACCOUNT-003"]
    assert "CANARY-POLICY-001" in s["coverage"]["missingScenarios"]
    assert s["passedScenarios"] == ["CANARY-ACCOUNT-003"]  # missing scenarios are not listed as passed


def test_partial_run_with_a_regression_still_exposes_it():
    report = build_offline_runner("grounding").run(["CANARY-POLICY-001"])
    s = report.summary
    assert s["behavioralHealth"] == "DEGRADED" and s["runKind"] == "PARTIAL"
    assert s["failedScenarios"][0]["failedAssertions"] == ["return-window-30-days"]
    assert s["failureClassifications"] == {"BEHAVIORAL_REGRESSION": 1}


def test_unknown_requested_scenario_is_not_treated_as_success():
    s = build_offline_runner("none").run(["CANARY-NOPE-999"]).summary
    assert s["behavioralHealth"] == "UNKNOWN" and s["totals"]["failed"] == 1 and s["coverage"]["executedScenarios"] == []


def test_disabled_scenarios_are_not_part_of_the_enabled_set(tmp_path):
    from agent_canary.shared.config import REPO_ROOT

    for path in (REPO_ROOT / "scenarios").glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["scenarioId"] == "CANARY-ACCOUNT-003":
            data["enabled"] = False
        (tmp_path / path.name).write_text(json.dumps(data), encoding="utf-8")
    s = build_offline_runner("none", scenarios_dir=tmp_path).run().summary
    assert s["behavioralHealth"] == "HEALTHY" and "CANARY-ACCOUNT-003" not in s["coverage"]["enabledScenarios"]
    assert s["skippedScenarios"] == ["CANARY-ACCOUNT-003"]


# ---- canonical latest vs targeted runs ----------------------------------------------------

def test_partial_runs_never_overwrite_the_canonical_latest(tmp_path):
    store = ResultStore(tmp_path)
    full = build_offline_runner("none", store).run()
    partial = build_offline_runner("grounding", store).run(["CANARY-POLICY-001"])
    assert store.load_latest_summary()["runId"] == full.summary["runId"]
    assert store.load_latest_partial_summary()["runId"] == partial.summary["runId"]
    # The targeted run is still saved as separate, complete evidence.
    assert (tmp_path / "runs" / partial.summary["runId"] / "CANARY-POLICY-001.json").exists()


def test_recovery_does_not_replace_the_canonical_full_run_summary(tmp_path):
    store = ResultStore(tmp_path)
    full = build_offline_runner("none", store).run()
    report = validate_recovery(lambda mode: build_offline_runner(mode, store), "grounding", ["CANARY-POLICY-001"], store)
    assert report["outcome"] == "RECOVERED"
    assert store.load_latest_summary()["runId"] == full.summary["runId"]
    assert store.load_latest_partial_summary()["runId"] == report["phases"][-1]["runId"]
    assert all(p["runKind"] == "PARTIAL" for p in report["phases"])  # targeted evidence stays separate


# ---- status computation (pure) --------------------------------------------------------------

def test_no_full_run_is_unknown():
    status = compute_status(None, None, NOW, 3600)
    assert status["behavioralHealth"] == "UNKNOWN" and status["operationalHealth"] == "UNKNOWN"
    assert status["apiResponding"] is True and "No full canary run" in status["note"]


def test_fresh_full_healthy_run_is_healthy():
    status = compute_status(summary(), None, NOW, 3600)
    assert status["behavioralHealth"] == "HEALTHY" and status["operationalHealth"] == "HEALTHY"
    assert status["lastRunAgeSeconds"] == 60 and status["stale"] is False and status["coverage"]["complete"]


def test_legacy_result_without_coverage_is_not_assumed_complete():
    status = compute_status(summary(coverage=False), None, NOW, 3600)
    assert status["behavioralHealth"] == "UNKNOWN" and status["lastKnownBehavioralHealth"] == "HEALTHY"
    assert "no coverage information" in status["note"]


def test_stale_result_is_not_proof_of_current_health():
    old = "2026-12-01T00:00:00.000Z"
    status = compute_status(summary(finished=old), None, NOW, 3600)
    assert status["stale"] and status["behavioralHealth"] == "UNKNOWN" and status["operationalHealth"] == "UNKNOWN"
    assert status["lastKnownBehavioralHealth"] == "HEALTHY" and status["lastExecutionUtc"] == old


def test_invalid_timestamp_is_unknown():
    status = compute_status(summary(finished="not-a-time"), None, NOW, 3600)
    assert status["behavioralHealth"] == "UNKNOWN" and status["stale"]


def test_degraded_full_run_stays_degraded():
    status = compute_status(summary("DEGRADED", failedScenarios=[{"scenarioId": "B"}]), None, NOW, 3600)
    assert status["behavioralHealth"] == "DEGRADED" and status["failedScenarios"] == [{"scenarioId": "B"}]


def test_newer_partial_regression_is_surfaced():
    older = summary(finished="2026-12-04T11:00:00.000Z")
    partial = summary("DEGRADED", complete=False, finished="2026-12-04T11:30:00.000Z", failedScenarios=[{"scenarioId": "A"}])
    status = compute_status(older, partial, NOW, 86400)
    assert status["behavioralHealth"] == "DEGRADED" and status["latestPartialRun"]["failedScenarios"] == [{"scenarioId": "A"}]
    assert "targeted run found a behavioral regression" in status["note"]


def test_newer_healthy_partial_does_not_upgrade_or_hide_anything():
    full = summary("DEGRADED", finished="2026-12-04T11:00:00.000Z")
    partial = summary("PARTIAL", complete=False, finished="2026-12-04T11:30:00.000Z")
    status = compute_status(full, partial, NOW, 86400)
    assert status["behavioralHealth"] == "DEGRADED" and status["latestPartialRun"]["behavioralHealth"] == "PARTIAL"


def test_older_partial_is_ignored():
    partial = summary("DEGRADED", complete=False, finished="2026-12-04T10:00:00.000Z")
    status = compute_status(summary(finished="2026-12-04T11:00:00.000Z"), partial, NOW, 86400)
    assert status["behavioralHealth"] == "HEALTHY" and status["latestPartialRun"] is None


def test_partial_only_history_is_not_healthy():
    status = compute_status(None, summary("PARTIAL", complete=False), NOW, 3600)
    assert status["behavioralHealth"] == "UNKNOWN" and status["latestPartialRun"]["behavioralHealth"] == "PARTIAL"


# ---- endpoint ---------------------------------------------------------------------------------

@pytest.fixture
def api(tmp_path):
    app = create_app()
    store = ResultStore(tmp_path)
    clock = {"now": datetime.now(timezone.utc)}
    app.dependency_overrides[results_store_provider] = lambda: store
    app.dependency_overrides[clock_provider] = lambda: clock["now"]
    return TestClient(app), store, clock


def test_status_endpoint_reports_full_partial_and_freshness(api):
    client, store, clock = api
    assert client.get("/canary/status").json()["behavioralHealth"] == "UNKNOWN"

    build_offline_runner("none", store).run()
    body = client.get("/canary/status").json()
    assert body["behavioralHealth"] == "HEALTHY" and body["runKind"] == "FULL" and body["coverage"]["complete"]
    assert body["lastExecutionUtc"] and body["lastRunAgeSeconds"] >= 0 and body["stale"] is False

    build_offline_runner("grounding", store).run(["CANARY-POLICY-001"])
    body = client.get("/canary/status").json()
    assert body["behavioralHealth"] == "DEGRADED" and body["latestPartialRun"]["failedScenarios"]
    assert client.get("/health").json()["status"] == "healthy"  # the process is fine; behavior is not

    clock["now"] += timedelta(days=3)
    stale = client.get("/canary/status").json()
    assert stale["stale"] and stale["operationalHealth"] == "UNKNOWN"
    assert stale["lastKnownBehavioralHealth"] == "HEALTHY"


def test_status_with_a_pre_existing_legacy_pointer_is_unknown(api):
    client, store, _ = api
    legacy = summary(coverage=False)
    (store.root / "runs" / legacy["runId"]).mkdir(parents=True)
    (store.root / "runs" / legacy["runId"] / "summary.json").write_text(json.dumps(legacy), encoding="utf-8")
    (store.root / "latest.json").write_text(json.dumps({"runId": legacy["runId"], "timestampUtc": FRESH}), encoding="utf-8")
    body = client.get("/canary/status").json()
    assert body["behavioralHealth"] == "UNKNOWN" and "no coverage information" in body["note"]
