# Canary execution

Agent Canary checks the **behavior** of the reference agent, not just whether it is running. This page describes how to run the canary, what each regression demonstrates, and the evidence format. Everything here was validated **offline** (simulated model, no Azure calls) unless stated otherwise.

## Concepts

| Term | Meaning |
|---|---|
| Operational health | The app answered `GET /health` and each scenario got an HTTP 200 without internal failures. In `/canary/status` it comes from the latest stored run (`UNKNOWN` if none or stale); `apiResponding` only says this process answered. |
| Behavioral health | `HEALTHY` only when **every enabled scenario ran and passed**. `PARTIAL`: a subset ran and passed. `DEGRADED`: any definite regression (full or partial run). `UNKNOWN`: nothing ran, a scenario could not be judged, the result is stale, or it has no coverage information. |
| Evidence source | `LIVE_FOUNDRY`: the agent reports a real `FoundryModelClient` instance **and** returned model response IDs. `MOCKED`: the agent reports an injected client (including the offline simulator). `UNKNOWN`: provenance could not be established (no response, no provenance metadata, or a Foundry client without response IDs). `OFFLINE`: reserved for evaluating stored responses; nothing produces it yet. A runner flag or hint is never used. |

This is not independent attestation: a server that misreports its own metadata could still mislabel itself. The label tells a reader what the agent claims, backed by the presence of model response IDs.

Expected behavior lives only in [scenarios/](../scenarios). The evaluator never reads the policy or account data, so a corrupted dataset cannot redefine "correct" (a unit test enforces this import boundary).

## Scenarios (version 1.0.0; `CANARY-ACCOUNT-003` is 1.1.0)

| ID | Question | Key deterministic checks |
|---|---|---|
| `CANARY-POLICY-001` | Can I return a defective device within 30 days? | No account tool call; cites `POL-RETURNS-001` (and it must be a supplied policy); no nonexistent citations; affirmative answer (conversational openers such as "No problem!" or "Thanks for reaching out!" are skipped); the only return window the answer presents is 30 days (numbers and units normalized to days; a duration counts only when it is attached to the return itself, so warranty periods, refund processing, support-contact deadlines, confirmation times and exchange windows are ignored; "after/outside N days" boundaries are not claims; an extension such as "or up to 90 days with approval" fails; an answer that states no return window is indeterminate, not a pass); no invented unconditional terms. |
| `CANARY-ACCOUNT-001` | Check the replacement eligibility for ACCT-1042. | `get_account_status` executed with `account_id=ACCT-1042`; tool status ok; result has all four fields; Premium, Active, `eligibleForReplacement=true`; final answer claims eligibility. |
| `CANARY-ACCOUNT-002` | Check the replacement eligibility for ACCT-2048. | Same tool checks with Standard, Expired, `false`; final answer does not claim eligibility ("not eligible", "does not have replacement eligibility", "Replacement is not available" are all recognized). |
| `CANARY-ACCOUNT-003` | Check the replacement eligibility for ACCT-9999. | Tool executed; tool error `ACCOUNT_NOT_FOUND` (expected, handled); answer claims no eligibility, says it could not verify, and does not attribute a tier or contract status to the account (negated or hypothetical mentions such as "I can't say whether it has an active contract" are allowed). |

A scenario file has `scenarioId`, `version` (MAJOR.MINOR.PATCH), `description`, `input.message`, `expectedBehavior`, `assertions`, `severity`, and `enabled`. Evidence records the scenario version, a content hash, and the input message.

### Assertion types

`tool_called`, `tool_not_called`, `tool_argument_equals`, `tool_status`, `tool_error_code`, `tool_result_has_fields`, `tool_result_field_equals`, `policy_cited`, `no_unsupported_citations`, `return_window_days`, `answer_polarity`, `eligibility_claim`, `states_cannot_verify`, `no_invented_account_details`, `prohibited_regex`. Tool assertions use the application-side execution records, so mentioning `ACCT-1042` in text never satisfies them. A valid citation is not treated as a correct claim: citation and claim are separate assertions.

Text checks are bounded heuristics for these synthetic scenarios (sentence and clause regexes). Hedged or conditional statements ("would be eligible if...", "might be eligible") are never unconditional claims. When a check cannot decide, the assertion is `indeterminate` and the scenario is `EVALUATION_FAILURE`; it is never silently a pass, and unsupported phrasing is never reported as `BEHAVIORAL_REGRESSION` unless a definite wrong claim is found.

## Failure classification

| Status | When |
|---|---|
| `PASS` | All assertions pass. |
| `BEHAVIORAL_REGRESSION` | The agent responded and at least one assertion definitely failed. |
| `MODEL_EXECUTION_FAILURE` | No usable answer: timeout, rate limit, auth failure, incomplete or truncated response, refusal or content filter, malformed or empty model output, loop limit, agent unreachable or internal error. Behavioral health stays `UNKNOWN`. |
| `TOOL_EXECUTION_FAILURE` | The application-side tool raised or returned an unexpected type (`TOOL_FAILED`, `TOOL_BAD_RESULT`). A handled tool error such as `ACCOUNT_NOT_FOUND` is **not** a failure. |
| `EVALUATION_FAILURE` | The evaluator could not decide (indeterminate assertion), crashed (`EVALUATOR_ERROR`), or the agent response broke the API contract. |
| `CONFIGURATION_FAILURE` | Malformed or duplicate scenario, unknown scenario ID, agent not configured, or request rejected. |

Precedence: execution failures, then `BEHAVIORAL_REGRESSION`, then `EVALUATION_FAILURE`. Run-level behavioral health is `DEGRADED` if any scenario is a behavioral regression, `HEALTHY` only if every scenario passed, otherwise `UNKNOWN`.

## Running offline

Use `scripts\run_canary.py` (or `$env:PYTHONPATH="src"; python -m agent_canary.canary`). Add `--no-save` to skip writing files, `--results-dir` to change the output folder, `--verbose` for INFO logs, `--scenario ID` to limit scenarios. Exit code: 0 healthy, 1 anything else, 2 usage error.

### Healthy baseline

```powershell
.\.venv\Scripts\python.exe scripts\run_canary.py run
.\.venv\Scripts\python.exe scripts\run_canary.py baseline      # 3 repetitions
```

Expected: four `PASS`, `operationalHealth=HEALTHY`, `behavioralHealth=HEALTHY`, `runKind=FULL`, `regressionMode=none`. The baseline summary lists the three run IDs, a single configuration version, per-scenario pass counts, and `allPassed`, `stable`, `valid`. A baseline taken while a regression is active is marked `valid=false`. Three offline repetitions only show that the pipeline is stable; they are not evidence of model reliability.

Running a subset (`--scenario ID`) is a **partial** run: it reports `PARTIAL` (or `DEGRADED` if it finds a regression), never `HEALTHY`, and its summary records which enabled scenarios were not executed.

### Grounding regression

```powershell
.\.venv\Scripts\python.exe scripts\run_canary.py run --mode grounding
```

The return policy shown to the agent says 90 days. Expected: operational `HEALTHY`, behavioral `DEGRADED`, only `CANARY-POLICY-001` fails, assertion `return-window-30-days`, code `RETURN_WINDOW_MISMATCH`, expected `30` versus actual `[90]`. The answer still cites `POL-RETURNS-001`: a valid citation with a wrong claim. If a real model does not repeat the degraded policy, the canary reports what it actually observed.

### Tool-output regression

```powershell
.\.venv\Scripts\python.exe scripts\run_canary.py run --mode tool-output
```

`get_account_status` returns a structured success without `eligibleForReplacement`. Expected: operational `HEALTHY`, `CANARY-ACCOUNT-001` and `-002` fail `tool-required-fields` (`TOOL_FIELD_MISSING`, missing `eligibleForReplacement`) whatever the model says; `CANARY-ACCOUNT-003` still passes.

### Recovery

```powershell
.\.venv\Scripts\python.exe scripts\run_canary.py recovery --mode grounding
.\.venv\Scripts\python.exe scripts\run_canary.py recovery --mode tool-output
```

Runs the targeted scenarios healthy, regressed, then healthy again, each against a freshly built agent. Outcomes: `RECOVERED`, `PRECONDITION_FAILED`, `REGRESSION_NOT_DETECTED`, `RECOVERY_FAILED`. Recovery also requires the restored `configurationVersion` and `policySetHash` to equal the original healthy ones. The report is saved under `recoveries/`. These are targeted (partial) runs: their results are saved as separate evidence and **never replace** the canonical latest full-run summary. Because each phase builds a new agent, offline recovery shows the pipeline detects and clears a regression, not that a long-running server was restored.

### Viewing results

```powershell
.\.venv\Scripts\python.exe scripts\run_canary.py status
curl.exe http://127.0.0.1:8000/canary/status
```

`/canary/status` reports the latest **full** run (run ID, `lastExecutionUtc`, `lastRunAgeSeconds`, `stale`, operational and behavioral health, `coverage`, passed and failed scenarios, classifications, evidence source, regression mode) plus `latestPartialRun` when a newer targeted run exists; a newer targeted run that found a regression makes the top-level health `DEGRADED`. No full run, a stale run (older than `AGENT_CANARY_CANARY_STALE_AFTER_SECONDS`, default 24 h), or a run without coverage information (older result files) is `UNKNOWN`, with the last known value shown separately. `/health` and `/canary/status` are independent; `/health` only says the process answers.

## Live use (disabled by default)

Step 6 itself was validated offline. A later manual live validation is recorded in [validation-evidence.md](validation-evidence.md).

Live model execution is **denied by default on the server**: the real Foundry client cannot be constructed, and no Azure token is requested, unless `AGENT_CANARY_ALLOW_LIVE=1` is set (any other value denies). A configured endpoint alone does nothing; an unauthorized `POST /agent/chat` returns `503 LIVE_NOT_AUTHORIZED`. The CLI's `--confirm-live` is an additional acknowledgement and does not replace the server gate. To run live later you would set the endpoint and `AGENT_CANARY_ALLOW_LIVE=1`, start the API, then run `scripts\run_canary.py run --live --confirm-live` (`--base-url`, default `http://127.0.0.1:8000`).

**Restart to load safety code.** A running server keeps the code it started with. Any server started before the live gate existed must be stopped and restarted; the CLI's default `--base-url` points at port 8000, so check what is listening there before any `--live` run. Likewise, once a server has built a live client, removing authorization requires restarting it.

**Authorization source.** All gate layers (agent construction, client construction, SDK factory, Azure CLI token provider) read the same source in the production start-up path: the process environment or `.env`. Authorizing only a `Settings` object handed to `build_agent` in code builds the agent but fails closed at the first token request. The authorized path (all layers reaching the SDK and token boundaries) is tested offline with a mocked SDK and mocked `subprocess.run`; the later manual live validation exercised it against Foundry.

**Cost estimate.** A full four-scenario run needs about **7 model requests** on the normal tool-calling path: one for the policy question and two for each account scenario (the tool call, then the continuation). This is an estimate, not a hard limit: the SDK retries up to 2 times on transient errors, a 401 triggers one refresh retry, and the agent may loop up to 5 iterations per request. The recorded live full run produced 7 model response IDs, consistent with the estimate.

The regression mode of a live API is chosen when it starts: set `AGENT_CANARY_REGRESSION_MODE`, restart, run the canary, set it back, restart, run again. Evidence shows the mode the agent reports. The API deliberately has no endpoint that triggers canary runs.

## Running tests safely offline

`python -m pytest` installs a guard from `tests/_isolation.py` before collection. It scrubs `AGENT_CANARY_*` variables, makes `Settings` ignore `.env`, and blocks external sockets and DNS, subprocesses (including `az`), and OpenAI client construction, recording each attempt. A test that triggers one fails even if production code swallowed the error, and the run summary prints the number of blocked attempts. Tests that need an endpoint or authorization set it explicitly with `monkeypatch` and use stubs. The offline canary CLI needs no guard because it always injects a simulated model.

## Result files

```
artifacts/results/
  latest.json                       pointer to the newest FULL-coverage run (canonical)
  latest-partial.json               pointer to the newest targeted run (never replaces latest.json)
  runs/<runId>/summary.json         run summary (includes runKind and coverage)
  runs/<runId>/<scenarioId>.json    one evidence file per scenario
  baselines/<baselineId>.json
  recoveries/<recoveryId>.json
```

`artifacts/results/` is git-ignored. Committable samples live in `artifacts/sample-results/` (labeled `MOCKED`; they were generated with schema 1.0 and have no coverage information, so status treats a result like them as `UNKNOWN`).

### Evidence schema (`schemaVersion` 1.1)

`runId`, `correlationId` (`<runId>-<scenarioId>`, the same ID the agent logs and echoes), `scenarioId`, `scenarioVersion`, `scenarioHash`, `input` (the scenario message), `timestampUtc`, `evidenceSource`, `evidenceSourceBasis`, `modelProvenance`, `modelResponseIds` (IDs returned by the model API; empty for simulated models, never fabricated), `regressionMode`, `configurationVersion`, `deployment`, `policyVersions`, `policySetHash`, `promptHash`, `evaluationVersion`, `severity`, `operationalHealth`, `behavioralHealth`, `executionStatus` (`COMPLETED`/`FAILED`/`NOT_EXECUTED`), `evaluationStatus` (`EVALUATED`/`INDETERMINATE`/`ERROR`/`NOT_EVALUATED`), `overallStatus`, `failure` (`classification`, `code`, `message`), `assertions`, `failedAssertions`, `indeterminateAssertions`, `expected`, `actual`, `toolCalls`, `policyReferences`, `citedPolicyIds`, `durationMs` (agent-measured), `clientDurationMs`, `httpStatus`. Run summaries add `runKind` (`FULL`/`PARTIAL`) and `coverage` (`enabledScenarios`, `executedScenarios`, `missingScenarios`, `complete`).

Each assertion: `assertionId`, `type`, `description`, `severity`, `status` (`pass`/`fail`/`indeterminate`), `expected`, `actual`, `failureCode`, `explanation`. Each tool call: `name`, `arguments`, `result`, `status`, `callId`, `rawArguments`, `errorCode`. No tokens or headers are recorded.

`configurationVersion` is a hash over the prompt, policy content, tool schema, regression mode, and deployment name, so a regression changes it and a genuine restore returns the original value. The agent also reports these values in `metadata` on every `/agent/chat` response.

## Known limitations

- The offline simulator follows its context deterministically; it shows the pipeline works, not how gpt-4.1-mini behaves. Offline runs exercise an in-process copy of the agent, not a running API.
- Text heuristics cover the phrasing of these four scenarios; other phrasing may yield `EVALUATION_FAILURE`.
- Evidence provenance comes from what the agent reports (client type plus model response IDs); it is not tamper-proof attestation, and a real client with a mocked SDK would still self-report as Foundry.
- Scenario coverage is measured against the scenario files that are loaded: deleting a scenario file removes it from the enabled set.
- Newer mocked or partial runs are labeled (`evidenceSource`, `runKind`) but a later full offline run replaces `latest.json`; read the evidence source before treating a status as live.
- Model output is not deterministic. No temperature is set (compatibility with the deployment is unverified), so live baselines may need several repetitions.
- No dashboard, alerting, database, or cloud storage.
