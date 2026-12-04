"""Command-line runner: ``python -m agent_canary.canary <command>``.

Offline (MOCKED) is the default and never calls Azure. ``--live`` talks to an
already-running reference agent API, which then makes real (billable) Foundry
calls, so it requires ``--confirm-live``.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import httpx

from agent_canary.canary.offline import build_offline_runner
from agent_canary.canary.results import ResultStore, ResultStoreError
from agent_canary.canary.runner import CanaryRunner, HttpAgentInvoker, RunReport
from agent_canary.canary.scenarios import load_scenarios
from agent_canary.canary.status import compute_status
from agent_canary.canary.workflows import DEFAULT_RECOVERY_TARGETS, run_baseline, validate_recovery
from agent_canary.shared.config import Settings
from agent_canary.shared.logging_config import configure_logging

MODES = ("none", "grounding", "tool-output")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m agent_canary.canary", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser, with_mode: bool) -> None:
        if with_mode:
            p.add_argument("--mode", choices=MODES, default="none", help="regression mode (offline only)")
        p.add_argument("--scenario", action="append", dest="scenarios", help="scenario ID to run (repeatable)")
        p.add_argument("--live", action="store_true", help="run against a live API (billable Foundry calls)")
        p.add_argument("--confirm-live", action="store_true", help="acknowledge that --live makes billable model calls")
        p.add_argument("--base-url", default="http://127.0.0.1:8000", help="API base URL for --live")
        p.add_argument("--results-dir", type=Path, help="where to write results (default: artifacts/results)")
        p.add_argument("--scenarios-dir", type=Path, help="scenario definitions (default: scenarios/)")
        p.add_argument("--no-save", action="store_true", help="do not write result files")
        p.add_argument("--verbose", action="store_true", help="show INFO logs")

    run = sub.add_parser("run", help="run the canary scenarios once")
    common(run, True)
    base = sub.add_parser("baseline", help="run the healthy configuration several times")
    common(base, False)
    base.add_argument("--repetitions", type=int, default=3)
    rec = sub.add_parser("recovery", help="healthy -> regression -> restored (offline only)")
    rec.add_argument("--mode", choices=MODES[1:], required=True)
    rec.add_argument("--scenario", action="append", dest="scenarios")
    rec.add_argument("--results-dir", type=Path)
    rec.add_argument("--scenarios-dir", type=Path)
    rec.add_argument("--no-save", action="store_true")
    rec.add_argument("--verbose", action="store_true")
    status = sub.add_parser("status", help="print the latest stored run summary")
    status.add_argument("--results-dir", type=Path)
    return parser


def _store(args: argparse.Namespace, settings: Settings) -> ResultStore | None:
    if getattr(args, "no_save", False):
        return None
    return ResultStore(args.results_dir or settings.resolved_results_path)


def _live_runner(args: argparse.Namespace, settings: Settings, store: ResultStore | None) -> CanaryRunner:
    client = httpx.Client(base_url=args.base_url, timeout=max(60.0, settings.model_timeout_seconds * 4))
    scenarios = load_scenarios(args.scenarios_dir or settings.scenarios_dir)
    return CanaryRunner(HttpAgentInvoker(client), scenarios, store)


def _print_report(report: RunReport) -> None:
    s = report.summary
    print(f"Run {s['runId']}  [{s['evidenceSource']}]  regressionMode={s['regressionMode']}  config={s['configurationVersion']}")
    print(f"  operationalHealth={s['operationalHealth']}  behavioralHealth={s['behavioralHealth']}  runKind={s['runKind']}")
    if s["coverage"]["missingScenarios"]:
        print(f"  coverage: PARTIAL, not run: {', '.join(s['coverage']['missingScenarios'])}")
    for item in report.evidence:
        print(f"  {item['overallStatus']:<24} {item['scenarioId']} v{item['scenarioVersion']}  ({item['durationMs']} ms)")
        if item["failure"] and item["overallStatus"] != "PASS":
            print(f"      {item['failure']['code']}: {item['failure']['message']}")
        for a in item["assertions"]:
            if a["status"] != "pass":
                print(f"      [{a['status']}] {a['assertionId']}: expected={json.dumps(a['expected'])} actual={json.dumps(a['actual'])}")


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    settings = Settings()
    configure_logging("INFO" if getattr(args, "verbose", False) else "WARNING")

    if args.command == "status":
        try:
            reader = ResultStore(args.results_dir or settings.resolved_results_path)
            status = compute_status(
                reader.load_latest_summary(),
                reader.load_latest_partial_summary(),
                datetime.now(timezone.utc),
                settings.canary_stale_after_seconds,
            )
        except ResultStoreError as exc:
            print(f"Stored result unreadable: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(status, indent=2))
        return 0

    store = _store(args, settings)
    live = getattr(args, "live", False)
    if live:
        if not args.confirm_live:
            print("--live makes real, billable Foundry calls through the running API (about 7 model requests per full run, more with retries). Re-run with --confirm-live. The API must also have AGENT_CANARY_ALLOW_LIVE=1.", file=sys.stderr)
            return 2
        if getattr(args, "mode", "none") != "none":
            print("In live mode the regression mode is set when the API starts (AGENT_CANARY_REGRESSION_MODE); restart it instead of using --mode.", file=sys.stderr)
            return 2

    if args.command == "run":
        runner = _live_runner(args, settings, store) if live else build_offline_runner(args.mode, store, args.scenarios_dir)
        report = runner.run(args.scenarios)
        _print_report(report)
        return 0 if report.summary["behavioralHealth"] == "HEALTHY" and report.summary["operationalHealth"] == "HEALTHY" else 1

    if args.command == "baseline":
        if live:
            runner = _live_runner(args, settings, store)
            factory = lambda _mode: runner  # noqa: E731
        else:
            factory = lambda mode: build_offline_runner(mode, store, args.scenarios_dir)  # noqa: E731
        baseline = run_baseline(factory, store, args.repetitions, args.scenarios)
        print(json.dumps({k: baseline[k] for k in ("baselineId", "evidenceSource", "repetitions", "allPassed", "stable", "valid", "configurationVersions", "runIds")}, indent=2))
        return 0 if baseline["allPassed"] and baseline["valid"] else 1

    if args.command == "recovery":
        targets = args.scenarios or DEFAULT_RECOVERY_TARGETS[args.mode]
        report = validate_recovery(lambda mode: build_offline_runner(mode, store, args.scenarios_dir), args.mode, targets, store)
        print(f"Recovery {report['recoveryId']} [{report['evidenceSource']}] mode={report['regressionMode']} -> {report['outcome']}")
        for phase in report["phases"]:
            print(f"  {phase['phase']:<15} mode={phase['regressionMode']:<11} operational={phase['operationalHealth']:<8} behavioral={phase['behavioralHealth']:<9} config={phase['configurationVersion']}")
            for sid, view in phase["targets"].items():
                print(f"      {sid}: {view['overallStatus']} {view['failedAssertions']}")
        return 0 if report["outcome"] == "RECOVERED" else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
