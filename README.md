# Agent Canary

Agent Canary is a proof of concept for continuously validating the behavioral health of an AI agent.

The PoC demonstrates how an agent can remain operationally available while a critical business journey silently regresses. Agent Canary runs versioned synthetic scenarios, evaluates expected behavior, and records evidence explaining each failure.

## Status

- **Reference agent** – implemented; four live Foundry scenarios were validated manually (policy answer, premium, expired, and unknown account).
- **Canary (Step 6)** – four versioned scenarios, a deterministic evaluator, two reversible regression modes, evidence capture, baseline and recovery workflows, and `GET /canary/status` are implemented and **validated offline only** (mocked model, no Azure calls).
- **Not done yet** – live regression detection against Foundry, the dashboard, Azure Monitor alerting.

## Reference agent

A "Contoso Device Support" agent (all data synthetic) running on the Foundry deployment `agent-canary-gpt41-mini` through the OpenAI Responses API. It handles:

- **Policy questions** – all three policies in [data/knowledge/policies.json](data/knowledge/policies.json) (`POL-RETURNS-001`, `POL-WARRANTY-001`, `POL-PREMIUM-001`) are supplied to the model on every request. `policyReferences` lists cited IDs that match a supplied policy; `citedPolicyIds` lists every ID the model cited.
- **Account status** – the model calls the `get_account_status` tool, which is executed in application code against [data/synthetic/accounts.json](data/synthetic/accounts.json) (`ACCT-1042` Premium/Active/eligible, `ACCT-2048` Standard/Expired/not eligible). Executions are returned in `toolCalls` (including `callId`, `rawArguments`, `errorCode`).

Endpoints: `GET /health` (operational health only), `POST /agent/chat` (`{"message": "...", "correlationId": "optional"}`), and `GET /canary/status` (behavioral health from the latest stored canary run; `UNKNOWN` if none).

## Canary

Scenarios in [scenarios/](scenarios) define the expected behavior independently of the agent's data. The evaluator checks them deterministically against what the agent actually did (tool executions, tool results, citations, answer text) and classifies each result as `PASS`, `BEHAVIORAL_REGRESSION`, `MODEL_EXECUTION_FAILURE`, `TOOL_EXECUTION_FAILURE`, `EVALUATION_FAILURE`, or `CONFIGURATION_FAILURE`.

Two controlled regressions (synthetic data only, default is healthy):

- `grounding` – the return policy shown to the agent says 90 days instead of 30.
- `tool-output` – `get_account_status` succeeds but omits `eligibleForReplacement`.

In both, `/health` stays healthy while the canary reports `DEGRADED`.

```powershell
# Offline (MOCKED, no Azure): healthy run, regression runs, baseline, recovery
.\.venv\Scripts\python.exe scripts\run_canary.py run
.\.venv\Scripts\python.exe scripts\run_canary.py run --mode grounding
.\.venv\Scripts\python.exe scripts\run_canary.py run --mode tool-output
.\.venv\Scripts\python.exe scripts\run_canary.py baseline
.\.venv\Scripts\python.exe scripts\run_canary.py recovery --mode grounding
.\.venv\Scripts\python.exe scripts\run_canary.py status
```

Results are written as JSON under `artifacts/results/` (git-ignored); sanitized MOCKED samples are in [artifacts/sample-results/](artifacts/sample-results). Every record carries an `evidenceSource` (`LIVE_FOUNDRY`, `MOCKED`, or `UNKNOWN`) derived from what the agent reports, never from a runner flag. **Health is `HEALTHY` only when every enabled scenario ran and passed**; a passing subset is `PARTIAL`. `/canary/status` also shows the run's age and reports `UNKNOWN` for stale results. Live runs (`--live --confirm-live`, billable) are not part of the offline validation: a full 4-scenario run needs about 7 model requests in the normal tool-calling path (more with retries or extra tool iterations; not a hard billing limit). See [docs/canary-execution.md](docs/canary-execution.md).

## Local setup

1. Python 3.12 virtual environment with `requirements.lock.txt` installed (no native-compiled dependencies needed).
2. Start the API: `.\.venv\Scripts\python.exe -m uvicorn --app-dir src agent_canary.api.app:app --port 8000`. A running server keeps the code it started with, so restart any server started before the live gate existed. **Live model execution is disabled by default**: with no authorization, `POST /agent/chat` returns `503 LIVE_NOT_AUTHORIZED` even if an endpoint is configured.
3. To enable live execution later (billable), you must deliberately set **both** `AGENT_CANARY_FOUNDRY_ENDPOINT` (the `.../openai/v1/` URL) and `AGENT_CANARY_ALLOW_LIVE=1`, and have an active `az login`. Any other value of `AGENT_CANARY_ALLOW_LIVE` (empty, `0`, `true`...) denies. Do not set it unless you intend to spend model requests.
4. Run tests (offline; no Azure access or model charges): `.\.venv\Scripts\python.exe -m pytest`. Tests install a fail-closed guard first (it blocks external network, DNS, subprocesses such as `az`, and OpenAI client construction, and ignores `.env` and `AGENT_CANARY_*` variables), so a populated `.env` is never read or used.

## Authentication

Local development uses Azure CLI tokens (`az.cmd account get-access-token`, resource `https://ai.azure.com`) obtained via subprocess, cached in memory, and refreshed before expiry. Tokens are never logged or returned. Managed identity for hosted deployments is a later deployment concern. Details: [docs/reference-agent.md](docs/reference-agent.md).

## Known limitations

- Unit tests and offline canary runs use mocked or simulated models; they do not prove live model behavior or live regression detection.
- Offline canary runs exercise an in-process copy of the agent, not a running API.
- Text assertions are bounded heuristics for these synthetic scenarios; an answer they cannot interpret is reported as `EVALUATION_FAILURE`, not a pass.
- Regression modes are set when the API process starts (`AGENT_CANARY_REGRESSION_MODE`); switching a live API requires a restart.
- Single-turn conversations only; no database; not production-ready.

## Security

- Use synthetic data only.
- Do not commit credentials, secrets, tenant IDs, subscription IDs, or customer data.
- Store local configuration in `.env`, which is excluded from Git.
