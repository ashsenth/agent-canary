# Validation evidence

This page records what was actually run and observed, where the evidence lives, and what it does and does not show. All scenarios use synthetic Contoso Device Support data.

## How to read this evidence

| Kind | Where | Tracked in Git | What it is |
|---|---|---|---|
| Recorded live validation (2026-12-04) | `artifacts/results/` on the author's machine | **No** (`artifacts/*` is git-ignored) | Per-scenario evidence JSON and run summaries from runs against the live Microsoft Foundry deployment (evidence source `LIVE_FOUNDRY`). The figures below were read from these files. |
| Visualizations of those runs | [`docs/images/`](images) | Yes | Static SVGs drawn from the recorded values. They are **visualizations of recorded results, not screenshots of a running application**. |
| Sanitized offline samples | [`artifacts/sample-results/`](../artifacts/sample-results) | Yes | Evidence from the offline simulated model (labeled `MOCKED`). They show the evidence format, not live behavior. |
| Automated tests | [`tests/`](../tests) | Yes | Offline; no Azure access. |

The raw live evidence is not committed, so a reader of the repository cannot re-open those files. Reproducing the live runs requires deliberate authorization and may incur Azure charges (see the [README quick start](../README.md#8-quick-start)).

## Recorded live runs

Evidence source `LIVE_FOUNDRY` means the agent reported a real Foundry client and returned model response IDs. It is self-reported by the agent, not independently attested.

### Individual scenario runs (before the full baseline)

| Completed (UTC) | Run | Scenario | Result |
|---|---|---|---|
| 12:52:41 | `run-20261204T125236Z-8eec296b` | `CANARY-POLICY-001` | PASS |
| 12:56:01 | `run-20261204T125558Z-e3311b26` | `CANARY-ACCOUNT-001` | PASS |
| 12:59:22 | `run-20261204T125919Z-20987872` | `CANARY-ACCOUNT-002` | PASS |
| 13:00:13 | `run-20261204T130011Z-a1d5f618` | `CANARY-ACCOUNT-003` | PASS |

Each was a targeted (partial) run, so its behavioral health was `PARTIAL`, never `HEALTHY`.

### Healthy baseline: one full run

![Healthy baseline: four of four scenarios pass, operational and behavioral health HEALTHY](images/healthy-baseline.svg)

| Field | Value |
|---|---|
| Run | `run-20261204T130134Z-49830268` (completed 13:01:46 UTC, 12,388 ms) |
| Coverage | FULL: 4 of 4 enabled scenarios executed |
| Results | 4 PASS (6, 9, 9 and 7 assertions respectively) |
| Operational / behavioral health | HEALTHY / HEALTHY |
| Configuration | `cfg-7a12830f2471`, regression mode `none` |
| Model requests | 7 response IDs recorded (1 + 2 + 2 + 2), matching the documented estimate |

This was a single full run, not the three-repetition baseline workflow, and not a statistical measure of model reliability.

### Grounding regression

![Grounding regression: operational HEALTHY, behavioral DEGRADED, RETURN_WINDOW_MISMATCH](images/grounding-regression.svg)

| Field | Value |
|---|---|
| Run | `run-20261204T130815Z-378a6d2c` (13:08:20 UTC), targeted: `CANARY-POLICY-001` only |
| Injection | The policy text shown to the agent said 90 days instead of 30 (`AGENT_CANARY_REGRESSION_MODE=grounding`) |
| Agent response | Stated both "within 30 days" and "within 90 days", citing `POL-RETURNS-001` |
| Detection | `return-window-30-days` failed: expected 30, return windows stated `[30, 90]`; classification `BEHAVIORAL_REGRESSION`, code `RETURN_WINDOW_MISMATCH` |
| Citation | `cites-return-policy` passed: the citation was valid and did not hide the wrong claim |
| Health | Operational HEALTHY, behavioral DEGRADED |
| Configuration | `cfg-9ba37b21be4a`; policy-set hash `3ee443562d4eb9aa` (healthy `7d2f8c22d2e849b6`) |

The model did not simply echo the degraded policy: it produced contradictory guidance. The canary reports what was observed.

### Tool-output regression

![Tool-output regression: eligibleForReplacement missing, TOOL_FIELD_MISSING, operational HEALTHY, behavioral DEGRADED](images/tool-output-regression.svg)

| Field | Value |
|---|---|
| Run | `run-20261204T131337Z-ef7c4777` (13:13:42 UTC), targeted: `CANARY-ACCOUNT-001` only |
| Injection | `get_account_status` kept returning status `ok` but omitted `eligibleForReplacement` (`AGENT_CANARY_REGRESSION_MODE=tool-output`) |
| Tool evidence | A real application-side execution for `ACCT-1042`; result had `accountId`, `supportTier`, `contractStatus` only |
| Detection | `tool-required-fields` and `tool-eligible-true` failed with `TOOL_FIELD_MISSING`; classification `BEHAVIORAL_REGRESSION` |
| Model answer | Did not claim eligibility; `answer-claims-eligible` was `indeterminate` and did not decide the outcome |
| Health | Operational HEALTHY, behavioral DEGRADED |
| Configuration | `cfg-e5fe0b7b9e3e` |

### Recovery

![Recovery: targeted policy and account scenarios pass after the healthy configuration was restored](images/recovery.svg)

| Run | Scenario | Result |
|---|---|---|
| `run-20261204T131727Z-9c2f3aa6` (13:17:30 UTC) | `CANARY-POLICY-001` | PASS (6/6) |
| `run-20261204T131800Z-20fe33d7` (13:18:03 UTC) | `CANARY-ACCOUNT-001` | PASS (9/9) |

Both ran with regression mode `none`, configuration `cfg-7a12830f2471` and policy-set hash `7d2f8c22d2e849b6`, identical to the healthy baseline. These were **targeted recovery checks**, not another complete four-scenario baseline, so their behavioral health is `PARTIAL`. `CANARY-ACCOUNT-002` and `CANARY-ACCOUNT-003` were not re-run after restoration.

## Offline test validation

430 automated tests passed in the last recorded full run, executed under a fail-closed isolation guard (no external network, no Azure authentication, no real model client). This count is historical: it was not re-run when this page and the README were written. Offline tests and the simulated model do not establish real-model reliability.

## What this evidence does not show

- Statistical reliability: each live scenario ran once or twice, and model output varies.
- Independent proof of provenance: `LIVE_FOUNDRY` is the agent's own report plus the presence of model response IDs.
- Coverage beyond the four scenarios in [`scenarios/`](../scenarios).
- Production behavior: there is no scheduling, alerting, or Azure Monitor integration.

See [Canary execution](canary-execution.md) for the evidence schema, classifications and limitations.
