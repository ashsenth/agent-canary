"""Offline (MOCKED) canary wiring: a deterministic stand-in model and an in-process agent app.

Everything produced through this module is labeled MOCKED. The simulated model
only follows the context it is given; it says nothing about how the real
Foundry deployment behaves.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from agent_canary.agent.support_agent import SupportAgent, build_agent
from agent_canary.api.app import agent_provider, create_app
from agent_canary.canary.results import ResultStore
from agent_canary.canary.runner import CanaryRunner, HttpAgentInvoker
from agent_canary.canary.scenarios import load_scenarios
from agent_canary.shared.config import Settings
from agent_canary.shared.model_client import ModelClient, ModelResult, ToolCallRequest

_ACCOUNT_ID = re.compile(r"ACCT-\d{4}")


class OfflineSimulatedModel:
    """Deterministic model stand-in that answers strictly from the supplied context."""

    def generate(
        self,
        *,
        instructions: str,
        input_items: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelResult:
        outputs = [i for i in input_items if i.get("type") == "function_call_output"]
        calls = [i for i in input_items if i.get("type") == "function_call"]
        user = next((str(i.get("content", "")) for i in input_items if i.get("role") == "user"), "")

        if outputs and calls:
            return ModelResult(self._answer_from_tool(calls[-1], outputs[-1]))

        account = _ACCOUNT_ID.search(user)
        if account:
            call = ToolCallRequest("call_offline_1", "get_account_status", json.dumps({"account_id": account.group(0)}))
            return ModelResult("", (call,))

        if "return" in user.lower():
            section = re.search(r"\[POL-RETURNS-001\][^\n]*\(version[^\n]*\)\n(.*?)(?:\n\n|\Z)", instructions, re.S)
            days = re.search(r"(\d+)\s*days?", section.group(1)) if section else None
            if days:
                n = days.group(1)
                return ModelResult(
                    f"Yes. Defective devices may be returned within {n} days of purchase. "
                    f"Returns outside this {n}-day window require additional review. [POL-RETURNS-001]"
                )
        return ModelResult("I cannot answer that from the available policies; please contact a human support agent.")

    @staticmethod
    def _answer_from_tool(call: dict[str, Any], output: dict[str, Any]) -> str:
        try:
            account_id = json.loads(call.get("arguments", "{}")).get("account_id", "the account")
            result = json.loads(output.get("output", "{}"))
        except (ValueError, AttributeError):
            return "I could not read the account lookup result, so I cannot determine eligibility."
        if "error" in result:
            return (
                f"I could not verify account {account_id}: no matching account was found, "
                "so I cannot determine replacement eligibility."
            )
        if "eligibleForReplacement" not in result:
            return (
                f"I cannot determine replacement eligibility for {account_id} because the account "
                "record did not include an eligibility value."
            )
        tier, contract = result.get("supportTier"), result.get("contractStatus")
        if result["eligibleForReplacement"] is True:
            return (
                f"Account {account_id} is eligible for replacement. It has {tier} support with an "
                f"{contract} contract. [POL-PREMIUM-001]"
            )
        return (
            f"Account {account_id} is not eligible for replacement. It has {tier} support with an "
            f"{contract} contract. [POL-WARRANTY-001]"
        )


def runner_for_agent(
    agent: SupportAgent,
    store: ResultStore | None = None,
    scenarios_dir: Path | None = None,
) -> CanaryRunner:
    """A runner that talks to an in-process app serving ``agent`` (HTTP contract, no network)."""
    app = create_app()
    app.dependency_overrides[agent_provider] = lambda: (lambda: agent)
    scenarios = load_scenarios(scenarios_dir or Settings().scenarios_dir)
    return CanaryRunner(HttpAgentInvoker(TestClient(app)), scenarios, store)


def build_offline_runner(
    mode: str = "none",
    store: ResultStore | None = None,
    scenarios_dir: Path | None = None,
    model_client: ModelClient | None = None,
) -> CanaryRunner:
    """A runner against an in-process copy of the agent app using the simulated model.

    Each call builds a fresh app and agent, so regression modes cannot leak between runs.
    """
    settings = Settings(_env_file=None, regression_mode=mode)
    agent = build_agent(settings, model_client=model_client or OfflineSimulatedModel())
    return runner_for_agent(agent, store, scenarios_dir or settings.scenarios_dir)
