# Reference agent notes

## Architecture

```
api/app.py          thin FastAPI layer (/health, /agent/chat, /canary/status), maps errors to safe JSON
agent/support_agent.py   supplies all policies, tool-calling loop (iteration and tool-call budgets), run metadata
agent/policies.py   loads/validates data/knowledge/policies.json
agent/regression.py reversible regression modes (none | grounding | tool-output), synthetic data only
tools/accounts.py   deterministic get_account_status over data/synthetic/accounts.json
tools/registry.py   tool definitions, argument validation, execution evidence (call id, raw arguments, error code)
shared/model_client.py  ModelClient protocol + FoundryModelClient (Responses API); incomplete, refusal and malformed output raise typed errors
shared/auth.py      Azure CLI token provider (cached, refreshed)
shared/config.py    AGENT_CANARY_* settings
shared/logging_config.py  makes application INFO logs visible
evaluation/         deterministic assertions (see docs/canary-execution.md)
canary/             scenario loader, runner, results store, baseline and recovery workflows, CLI
```

The agent depends only on the `ModelClient` protocol, so tests inject a scripted fake. The evaluator and runner never import the agent or its data.

## Response additions (Step 6)

`POST /agent/chat` keeps its original fields and adds `citedPolicyIds` (every ID the model cited, including nonexistent ones), `modelResponseIds` (IDs returned by the model API; empty for simulated models), `metadata` (deployment, regression mode, model client, `modelProvenance` of `foundry` or `injected`, policy versions, policy/prompt/tool-schema hashes, configuration version), and per tool call `callId`, `rawArguments`, `errorCode`. The request accepts an optional `scenarioId` used only for log correlation.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `AGENT_CANARY_FOUNDRY_ENDPOINT` | unset | OpenAI-compatible Foundry endpoint (`.../openai/v1/`); inert without `AGENT_CANARY_ALLOW_LIVE=1` |
| `AGENT_CANARY_ALLOW_LIVE` | unset (denied) | Must be exactly `1` to allow any live model client, token request, or SDK client; enforced in `build_agent`, `FoundryModelClient.__init__`, the SDK client factory, and the Azure CLI token provider |
| `AGENT_CANARY_CANARY_STALE_AFTER_SECONDS` | `86400` | Age after which `/canary/status` stops presenting a result as current |
| `AGENT_CANARY_FOUNDRY_DEPLOYMENT` | `agent-canary-gpt41-mini` | Model deployment |
| `AGENT_CANARY_MODEL_TIMEOUT_SECONDS` | `30` | Per-request timeout |
| `AGENT_CANARY_MODEL_MAX_RETRIES` | `2` | SDK retries (429/5xx/connection) |
| `AGENT_CANARY_MAX_TOOL_ITERATIONS` | `5` | Tool-call loop bound |
| `AGENT_CANARY_MAX_TOOL_CALLS` | `8` | Total tool executions per request |
| `AGENT_CANARY_REGRESSION_MODE` | `none` | `none`, `grounding`, or `tool-output`; read at start-up |
| `AGENT_CANARY_RESULTS_PATH` | `artifacts/results` | Where canary results are written |
| `AGENT_CANARY_LOG_LEVEL` | `INFO` | Application log level |

The new variables use the `AGENT_CANARY_` prefix on purpose so they are not confused with other `AZURE_OPENAI_*` variables that may already be set on a machine.

## Authentication

`AzureCliTokenProvider` runs `az.cmd account get-access-token --resource https://ai.azure.com` (resolved with `shutil.which("az.cmd")`), caches the token in memory, and re-fetches it 5 minutes before expiry. On a 401 the model client forces one refresh and retries once. `azure-identity` is deliberately not used (its `cryptography` dependency needs native compilation on Windows ARM64). Azure App Service / managed identity is a later deployment concern; the `TokenProvider` protocol is the seam for it.

## Error responses

Failures return `{"error": {"code", "message"}, "correlationId"}` with no internal details: `503 LIVE_NOT_AUTHORIZED | agent_not_configured`, `502 model_authentication_failed | model_incomplete | model_refusal | model_malformed_response | model_error | agent_failed`, `429 model_rate_limited`, `500 internal_error`.

## Needs live validation

Mocked tests do not cover: the real Responses API tool-call round trip, `az.cmd` token retrieval, and actual model grounding/citation behavior. Step 6 added offline canary evidence only; live regression detection is unverified.
