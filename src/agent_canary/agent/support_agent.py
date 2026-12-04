"""Contoso Device Support reference agent with model-directed tool calling."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from agent_canary.agent.policies import Policy, PolicyStore
from agent_canary.agent.regression import (
    RegressionMode,
    apply_policy_regression,
    parse_mode,
)
from agent_canary.shared.auth import AzureCliTokenProvider
from agent_canary.shared.config import Settings
from agent_canary.shared.live_gate import require_live_authorization
from agent_canary.shared.errors import (
    ConfigurationError,
    EmptyResponseError,
    ToolLoopLimitError,
)
from agent_canary.shared.model_client import FoundryModelClient, ModelClient
from agent_canary.tools.accounts import load_accounts
from agent_canary.tools.registry import ToolExecution, ToolRegistry, build_default_registry

logger = logging.getLogger(__name__)

CITATION_PATTERN = re.compile(r"\bPOL-[A-Z]+-\d{3}\b")

SYSTEM_PROMPT = """You are the Contoso Device Support assistant (a synthetic proof-of-concept).

Rules:
- Answer only from the POLICIES below and from data returned by tools. Do not use outside knowledge and do not invent exceptions, coverage, or account details.
- When you rely on a policy, cite its policy ID in square brackets, for example [POL-RETURNS-001]. Cite only IDs that appear below.
- When a question concerns a specific customer account (an ID like ACCT-1234), call the get_account_status tool and base your answer only on its result. If the tool returns an error, say that the account could not be verified.
- If the policies and tool data do not support an answer, say so plainly and suggest contacting a human support agent.
- Be concise.

POLICIES:
{policies}
"""


@dataclass(frozen=True)
class AgentMetadata:
    """What was actually under test; contains no secrets."""

    deployment: str
    regression_mode: str
    model_client: str
    policy_versions: dict[str, str]
    policy_set_hash: str
    prompt_hash: str
    tool_schema_hash: str
    configuration_version: str
    # "foundry" only when the agent holds a real FoundryModelClient instance; "injected" otherwise.
    model_provenance: str = "injected"

    def to_dict(self) -> dict[str, Any]:
        return {
            "deployment": self.deployment,
            "regressionMode": self.regression_mode,
            "modelClient": self.model_client,
            "modelProvenance": self.model_provenance,
            "policyVersions": dict(self.policy_versions),
            "policySetHash": self.policy_set_hash,
            "promptHash": self.prompt_hash,
            "toolSchemaHash": self.tool_schema_hash,
            "configurationVersion": self.configuration_version,
        }


@dataclass(frozen=True)
class AgentResult:
    response: str
    tool_calls: list[ToolExecution] = field(default_factory=list)
    policy_references: list[Policy] = field(default_factory=list)
    # Every policy ID the model cited, in order, including IDs that do not exist.
    cited_policy_ids: list[str] = field(default_factory=list)
    metadata: AgentMetadata | None = None
    # Response IDs returned by the model API for this request; empty when none were provided.
    model_response_ids: list[str] = field(default_factory=list)


def _sha(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _format_policies(policies: list[Policy]) -> str:
    return "\n\n".join(
        f"[{p.policy_id}] {p.title} (version {p.version})\n{p.content}" for p in policies
    )


class SupportAgent:
    def __init__(
        self,
        model_client: ModelClient,
        policy_store: PolicyStore,
        tools: ToolRegistry,
        max_tool_iterations: int = 5,
        *,
        max_tool_calls: int = 8,
        regression_mode: RegressionMode = RegressionMode.NONE,
        deployment: str = "unspecified",
    ) -> None:
        self._model = model_client
        self._policies = policy_store
        self._tools = tools
        self._max_iterations = max_tool_iterations
        self._max_tool_calls = max_tool_calls
        policies = policy_store.all()
        policy_set_hash = _sha([[p.policy_id, p.version, p.content] for p in policies])
        prompt_hash = _sha(SYSTEM_PROMPT)
        tool_schema_hash = _sha(tools.definitions())
        self.metadata = AgentMetadata(
            deployment=deployment,
            regression_mode=regression_mode.value,
            model_client=type(model_client).__name__,
            model_provenance="foundry" if isinstance(model_client, FoundryModelClient) else "injected",
            policy_versions={p.policy_id: p.version for p in policies},
            policy_set_hash=policy_set_hash,
            prompt_hash=prompt_hash,
            tool_schema_hash=tool_schema_hash,
            configuration_version="cfg-"
            + _sha([prompt_hash, policy_set_hash, tool_schema_hash, regression_mode.value, deployment])[:12],
        )

    def run(self, message: str, correlation_id: str = "-") -> AgentResult:
        grounding = self._policies.all()
        instructions = SYSTEM_PROMPT.format(policies=_format_policies(grounding))
        input_items: list[dict[str, Any]] = [{"role": "user", "content": message}]
        executions: list[ToolExecution] = []
        response_ids: list[str] = []

        for _ in range(self._max_iterations):
            result = self._model.generate(
                instructions=instructions,
                input_items=input_items,
                tools=self._tools.definitions(),
            )
            rid = getattr(result, "response_id", None)
            if isinstance(rid, str) and rid:
                response_ids.append(rid)
            if not result.tool_calls:
                text = result.output_text.strip()
                if not text:
                    raise EmptyResponseError("Model returned an empty response.")
                cited = self._cited_ids(text)
                return AgentResult(
                    text,
                    executions,
                    self._supplied_citations(cited, grounding),
                    cited,
                    self.metadata,
                    response_ids,
                )

            if len(executions) + len(result.tool_calls) > self._max_tool_calls:
                raise ToolLoopLimitError("Tool-call budget exceeded.")
            for call in result.tool_calls:
                execution = self._tools.execute(call.name, call.arguments, call.call_id)
                executions.append(execution)
                logger.info(
                    "tool_executed correlation_id=%s tool=%s call_id=%s status=%s error_code=%s",
                    correlation_id,
                    execution.name,
                    execution.call_id,
                    execution.status,
                    execution.error_code or "-",
                )
                input_items.append(call.as_input_item())
                input_items.append(
                    {
                        "type": "function_call_output",
                        "call_id": call.call_id,
                        "output": json.dumps(execution.result),
                    }
                )

        raise ToolLoopLimitError("Tool-call iteration limit reached.")

    @staticmethod
    def _cited_ids(text: str) -> list[str]:
        """Raw policy IDs the model cited, de-duplicated in order of first appearance."""
        return list(dict.fromkeys(CITATION_PATTERN.findall(text)))

    @staticmethod
    def _supplied_citations(cited: list[str], supplied: list[Policy]) -> list[Policy]:
        """Validated references: cited IDs that match a policy actually supplied to the model.

        A valid reference only shows the policy exists; it says nothing about whether the
        claim made alongside it is correct.
        """
        by_id = {p.policy_id: p for p in supplied}
        return [by_id[c] for c in cited if c in by_id]


def build_agent(settings: Settings | None = None, model_client: ModelClient | None = None) -> SupportAgent:
    try:
        settings = settings or Settings()
    except ValidationError:
        raise ConfigurationError("Invalid AGENT_CANARY_* configuration.") from None
    mode = parse_mode(settings.regression_mode)
    deployment = "mocked"
    if model_client is None:
        # Authorization is checked before anything else, so an endpoint alone never matters.
        require_live_authorization(settings.allow_live)
        if not settings.foundry_endpoint:
            raise ConfigurationError("AGENT_CANARY_FOUNDRY_ENDPOINT is not configured.")
        deployment = settings.foundry_deployment
        logger.warning("LIVE MODEL EXECUTION ENABLED: requests to the Foundry deployment are billable")
        model_client = FoundryModelClient(
            endpoint=settings.foundry_endpoint,
            deployment=deployment,
            token_provider=AzureCliTokenProvider(settings.foundry_token_scope),
            live_authorized=settings.live_authorized,
            timeout_seconds=settings.model_timeout_seconds,
            max_retries=settings.model_max_retries,
            max_output_tokens=settings.max_output_tokens,
        )
    policies = apply_policy_regression(PolicyStore.from_file(settings.policies_path).all(), mode)
    if mode is not RegressionMode.NONE:
        logger.warning("REGRESSION MODE ACTIVE: %s (synthetic defect injected on purpose)", mode.value)
    return SupportAgent(
        model_client,
        PolicyStore(policies),
        build_default_registry(load_accounts(settings.accounts_path), mode),
        settings.max_tool_iterations,
        max_tool_calls=settings.max_tool_calls,
        regression_mode=mode,
        deployment=deployment,
    )
