# Agent Canary

Agent Canary is a proof of concept for continuously validating the behavioral health of an AI agent.

The PoC demonstrates how an agent can remain operationally available while a critical business journey silently regresses. Agent Canary runs versioned synthetic scenarios, evaluates expected behavior, and records evidence explaining each failure.

## Status

Initial project setup is in progress.

## Security

- Use synthetic data only.
- Do not commit credentials, secrets, tenant IDs, subscription IDs, or customer data.
- Store local configuration in `.env`, which is excluded from Git.
