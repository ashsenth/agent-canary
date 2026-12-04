# Agent Canary: Behavioral Assurance for AI Agents

**An AI agent can be up, fast and returning HTTP 200 while giving customers the wrong answer.** Agent Canary is a proof of concept that detects this kind of silent *behavioral regression* by running versioned synthetic scenarios against the agent, checking the results with a deterministic evaluator, and keeping evidence that explains each failure.

The reference agent is a synthetic "Contoso Device Support" assistant running on a Microsoft Foundry model deployment (`gpt-4.1-mini`) through the OpenAI Responses API. Everything in the repository uses synthetic data.

**Jump to:** [Architecture](#3-architecture) · [Validated results](#6-validated-results) · [Visual evidence](#7-visual-evidence) · [Quick start](#8-quick-start) · [Limitations](#10-limitations-and-future-work) · [Evidence details](docs/validation-evidence.md)

## 1. Why it matters

Operational monitoring answers "is the service responding?". It does not answer "is the agent still correct?". A prompt change, a knowledge update or a tool that silently drops a field can leave latency, error rates and `/health` untouched while the agent tells customers the wrong return window or the wrong replacement eligibility. Agent Canary treats those business journeys as things to be tested continuously, separately from operational health.

## 2. What I built

- **Reference agent** (`src/agent_canary/agent`, `api`, `tools`): a FastAPI service with `GET /health` and `POST /agent/chat`. The model sees all three policies in [data/knowledge/policies.json](data/knowledge/policies.json) and calls the `get_account_status` tool, which runs in application code against [data/synthetic/accounts.json](data/synthetic/accounts.json). Responses include cited policy IDs and the tool executions that actually happened.
- **Canary system** (`src/agent_canary/canary`, `evaluation`): four versioned scenarios in [scenarios/](scenarios), a deterministic evaluator, evidence capture, and baseline and recovery workflows.
- **Behavioral status**: `GET /canary/status` reports behavioral health from the latest stored canary run, independently of `/health`.
- **Two reversible, controlled regressions** (`grounding`, `tool-output`), used to show that the canary notices what `/health` does not.
- **Live-use safety**: calls to the real model are denied by default and need deliberate authorization (see [Security](#security)).
- **Offline test suite and simulated model**: 19 test modules run without any Azure access; an offline mode produces clearly labeled `MOCKED` evidence.

## 3. Architecture

Only components that exist in this repository are shown.

```mermaid
flowchart LR
    subgraph Canary["Canary - CLI scripts/run_canary.py"]
        S["scenarios/*.json<br/>(4 versioned scenarios)"] --> R["CanaryRunner"]
        R --> E["Deterministic evaluator<br/>(assertions)"]
        E --> RS[("ResultStore<br/>artifacts/results/<br/>(git-ignored)")]
    end

    subgraph Agent["Reference agent - FastAPI"]
        H["GET /health"]
        C["POST /agent/chat"]
        ST["GET /canary/status"]
        SA["SupportAgent"]
        T["get_account_status tool"]
        D[("Synthetic data<br/>policies.json, accounts.json")]
        C --> SA
        SA <--> T
        T --> D
        SA -. "all policies in prompt" .-> D
    end

    G{{"Live gate<br/>AGENT_CANARY_ALLOW_LIVE=1"}}
    M["Foundry gpt-4.1-mini deployment<br/>(OpenAI Responses API,<br/>Azure CLI token)"]

    R -- "HTTP: /health, /agent/chat" --> H
    R -- "HTTP" --> C
    SA --> G --> M
    RS --> ST

    REG["Regression mode<br/>none | grounding | tool-output"] -. "read at API start-up" .-> SA
    OFF["Offline simulated model<br/>(MOCKED, in-process)"] -. "default CLI mode" .-> R
```

The canary calls the agent over HTTP, exactly as a client would, and judges what came back. The evaluator never uses the model to grade the model. The offline mode runs an in-process copy of the agent with a simulated model and labels its evidence `MOCKED`.

Not implemented: Azure Monitor or Application Insights integration, alerting, scheduling, a dashboard, a database.

## 4. How a canary works

1. **Scenario.** A versioned JSON file defines a question or account, the expected tool use, required tool-result fields, expected citations and expected claims, independent of the agent's own data.
2. **Run.** The runner checks `/health`, sends each scenario to `/agent/chat` and captures the answer, cited policy IDs, tool executions and results, response IDs and run metadata.
3. **Evaluate.** Deterministic assertions check tool use, tool-result fields, citations and answer claims (for example the stated return window). A claim the evaluator cannot interpret is `indeterminate`, never a silent pass.
4. **Classify.** Each scenario is `PASS`, `BEHAVIORAL_REGRESSION`, `MODEL_EXECUTION_FAILURE`, `TOOL_EXECUTION_FAILURE`, `EVALUATION_FAILURE` or `CONFIGURATION_FAILURE`.
5. **Record.** Evidence is saved under `artifacts/results/` with its coverage, configuration identity, policy-set hash and an evidence source (`LIVE_FOUNDRY`, `MOCKED` or `UNKNOWN`).
6. **Report.** Behavioral health is `HEALTHY` only if every enabled scenario ran and passed, `PARTIAL` for a passing subset, `DEGRADED` for any regression and `UNKNOWN` for missing, stale or legacy results. `GET /canary/status` exposes it next to the independent `/health`.
7. **Baseline and recovery.** `baseline` repeats full runs to record a healthy reference; `recovery` checks that behavior returns to it after a regression is removed.

Details: [docs/canary-execution.md](docs/canary-execution.md).

## 5. Controlled regressions

| Mode | What changes (synthetic) | What the canary should catch |
|---|---|---|
| `grounding` | The return policy shown to the agent says 90 days instead of 30 | Return window not 30 days (`RETURN_WINDOW_MISMATCH`) |
| `tool-output` | `get_account_status` still succeeds but omits `eligibleForReplacement` | Missing tool field (`TOOL_FIELD_MISSING`) |

The mode is read when the API starts (`AGENT_CANARY_REGRESSION_MODE`); changing it needs a restart. In both modes `/health` stays healthy.

## 6. Validated results

Live validation was run manually on 2026-12-04 against the Foundry deployment. The raw evidence files are **local and git-ignored**, so they are not in the repository; the figures below come from them and the visuals in [section 7](#7-visual-evidence) are drawn from them. Full run IDs and per-run detail: [docs/validation-evidence.md](docs/validation-evidence.md).

| Run | Scope | Outcome |
|---|---|---|
| Healthy baseline | One **full** run, 4 of 4 scenarios | 4 PASS; operational HEALTHY, behavioral HEALTHY; 12.4 s; 7 model responses |
| Grounding regression | Targeted run, `CANARY-POLICY-001` only (coverage PARTIAL) | `BEHAVIORAL_REGRESSION` / `RETURN_WINDOW_MISMATCH`; operational HEALTHY, behavioral DEGRADED |
| Tool-output regression | Targeted run, `CANARY-ACCOUNT-001` only (coverage PARTIAL) | `TOOL_FIELD_MISSING`; operational HEALTHY, behavioral DEGRADED |
| Recovery | Two targeted runs (`CANARY-POLICY-001`, `CANARY-ACCOUNT-001`), healthy configuration restored | Both PASS; configuration and policy hash match the baseline; behavioral PARTIAL |

What this shows: the same service reported healthy while the canary caught both regressions, and returned to passing once the healthy configuration was restored.

What this does not show: statistical reliability (each scenario ran once or twice), coverage beyond four scenarios, or independent proof of provenance (`LIVE_FOUNDRY` is the agent's own report plus the presence of model response IDs). The recovery checks did not re-run `CANARY-ACCOUNT-002` or `CANARY-ACCOUNT-003`.

**Offline tests.** 430 tests passed in the last recorded full run, under a fail-closed guard that blocks network, Azure authentication and real model clients. This count is historical and was not re-run when this README was written. The tracked [artifacts/sample-results/](artifacts/sample-results) files are `MOCKED` offline samples that show the evidence format, not live behavior.

## 7. Visual evidence

These are **visualizations of recorded results, not screenshots** of a running application; no UI exists yet.

![Healthy baseline: four of four scenarios pass, operational and behavioral health HEALTHY](docs/images/healthy-baseline.svg)
*Healthy baseline: one full live run, 4 of 4 scenarios pass.*

![Grounding regression: operational HEALTHY, behavioral DEGRADED, RETURN_WINDOW_MISMATCH](docs/images/grounding-regression.svg)
*Grounding regression: the agent states both 30 and 90 days; the citation is valid, the claim is wrong.*

![Tool-output regression: eligibleForReplacement missing, TOOL_FIELD_MISSING, operational HEALTHY, behavioral DEGRADED](docs/images/tool-output-regression.svg)
*Tool-output regression: the tool returns `ok` but omits `eligibleForReplacement`.*

![Recovery: targeted policy and account scenarios pass after the healthy configuration was restored](docs/images/recovery.svg)
*Recovery: targeted checks pass after restoring the healthy configuration (not a full baseline).*

## 8. Quick start

Requirements: Windows PowerShell, Python 3.12. Commands run from the repository root.

```powershell
# 1. Install (virtual environment at .venv)
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt

# 2. Offline tests: no Azure access, no charges
.\.venv\Scripts\python.exe -m pytest

# 3. Offline canary (MOCKED evidence, no Azure access)
.\.venv\Scripts\python.exe scripts\run_canary.py run
.\.venv\Scripts\python.exe scripts\run_canary.py run --mode grounding
.\.venv\Scripts\python.exe scripts\run_canary.py run --mode tool-output
.\.venv\Scripts\python.exe scripts\run_canary.py baseline
.\.venv\Scripts\python.exe scripts\run_canary.py recovery --mode grounding
.\.venv\Scripts\python.exe scripts\run_canary.py status
```

Options: `--scenario ID`, `--no-save`, `--results-dir`, `--verbose`. Exit code 0 means HEALTHY, 1 anything else, 2 a usage error.

Start the API (it does not call Azure unless live use is authorized):

```powershell
.\.venv\Scripts\python.exe -m uvicorn --app-dir src agent_canary.api.app:app --port 8000
```

A running server keeps the code it started with: restart any server started before the live gate existed. Without authorization, `POST /agent/chat` returns `503 LIVE_NOT_AUTHORIZED`.

### Live use (billable, opt-in)

Copy `.env.example` to `.env` (never commit it) and set `AGENT_CANARY_FOUNDRY_ENDPOINT` and `AGENT_CANARY_FOUNDRY_DEPLOYMENT`. Live execution additionally requires `AGENT_CANARY_ALLOW_LIVE=1` (exactly `1`; an endpoint alone does nothing) and an active `az login`. Then start the API and run:

```powershell
.\.venv\Scripts\python.exe scripts\run_canary.py run --live --confirm-live
```

A full four-scenario run takes about 7 model requests (an estimate, not a hard limit). Do this only if you intend to spend model requests.

| Variable | Purpose |
|---|---|
| `AGENT_CANARY_FOUNDRY_ENDPOINT` / `AGENT_CANARY_FOUNDRY_DEPLOYMENT` | Foundry endpoint and deployment name |
| `AGENT_CANARY_ALLOW_LIVE` | Must be exactly `1` to allow live model calls |
| `AGENT_CANARY_REGRESSION_MODE` | `none` (default), `grounding` or `tool-output`; read at API start-up |
| `AGENT_CANARY_RESULTS_PATH` | Where results are stored |
| `AGENT_CANARY_CANARY_STALE_AFTER_SECONDS` | Staleness limit for `/canary/status` (default 86400) |
| `AGENT_CANARY_LOG_LEVEL` | Log level |

Local authentication uses Azure CLI tokens, cached in memory and never logged. See [docs/reference-agent.md](docs/reference-agent.md).

## 9. Repository structure

```text
src/agent_canary/
  agent/        SupportAgent, policy loading, regression modes
  api/          FastAPI app and schemas (/health, /agent/chat, /canary/status)
  canary/       CLI, runner, scenarios, result store, workflows, status, offline mode
  evaluation/   Deterministic assertions and text analysis
  shared/       Config, live gate, Azure CLI auth, Foundry model client, logging
  tools/        get_account_status and tool registry
scenarios/      Four versioned canary scenarios (JSON)
data/           Synthetic policies and accounts
scripts/        run_canary.py (CLI), test_foundry_connection.py
tests/          Offline tests and the fail-closed isolation guard
docs/           Reference agent, canary execution, validation evidence, images/
artifacts/sample-results/   Tracked MOCKED sample evidence
```

## 10. Limitations and future work

- **Evidence is not reproducible from the repository alone.** Live evidence is git-ignored and its provenance is self-reported by the agent.
- **Small scale.** Four scenarios, single-turn conversations, one model deployment; live scenarios ran once or twice.
- **Bounded heuristics.** Text assertions are tuned to these synthetic scenarios; answers they cannot interpret are `indeterminate` or `EVALUATION_FAILURE`, not passes.
- **Offline mode** exercises an in-process copy of the agent with a simulated model, so it does not prove live behavior.
- **Manual operation.** The regression mode is set at API start-up, runs are started by hand, and there is no database.
- **Not implemented:** scheduling, alerting, Azure Monitor or Application Insights integration, a dashboard, managed identity for hosted deployment, and real screenshots.

## 11. Hack to Build context

Agent Canary is a Microsoft Hack-to-Build proof of concept. The goal was to show, end to end and with evidence, that behavioral health must be measured separately from operational health, and to build the smallest honest version of that: a working agent, deterministic behavioral checks, controlled regressions, recorded live validation, and clear statements of what is not yet proven.

## Security

- Use synthetic data only.
- Do not commit credentials, secrets, tenant IDs, subscription IDs or customer data.
- Local configuration lives in `.env`, which is excluded from Git.
- Live model calls are default-deny: the real client is not built and no Azure token is requested unless `AGENT_CANARY_ALLOW_LIVE=1`.
- Tests install a guard first that blocks network, DNS, subprocesses and OpenAI client construction, and ignores `.env`.
