"""Tool registry: model-facing definitions plus validated execution in application code."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from agent_canary.agent.regression import RegressionMode, apply_tool_regression
from agent_canary.tools.accounts import get_account_status

MAX_ARGUMENT_CHARS = 2000
# Codes meaning the application-side tool itself failed (as opposed to the model misusing it).
INTERNAL_FAILURE_CODES = frozenset({"TOOL_FAILED", "TOOL_BAD_RESULT"})


@dataclass(frozen=True)
class ToolExecution:
    """Evidence of one application-side tool execution attempt."""

    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    status: str  # "ok" or "error"
    call_id: str = ""
    raw_arguments: str = ""
    error_code: str | None = None

    @property
    def internal_failure(self) -> bool:
        return self.error_code in INTERNAL_FAILURE_CODES


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., dict[str, Any]]


def _error(code: str, message: str) -> dict[str, Any]:
    return {"error": {"code": code, "message": message}}


@dataclass
class ToolRegistry:
    tools: dict[str, ToolSpec] = field(default_factory=dict)

    def register(self, spec: ToolSpec) -> None:
        self.tools[spec.name] = spec

    def definitions(self) -> list[dict[str, Any]]:
        """Tool definitions in the Responses API function-tool format."""
        return [
            {
                "type": "function",
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            }
            for t in self.tools.values()
        ]

    def execute(self, name: str, raw_arguments: str, call_id: str = "") -> ToolExecution:
        """Validate and run a model-requested tool call. Never raises."""
        raw = raw_arguments if isinstance(raw_arguments, str) else ""

        def failed(arguments: dict[str, Any], code: str, message: str) -> ToolExecution:
            return ToolExecution(
                name, arguments, _error(code, message), "error", call_id, raw, code
            )

        spec = self.tools.get(name)
        if spec is None:
            return failed({}, "UNKNOWN_TOOL", "Requested tool does not exist.")

        arguments, problem = self._parse_arguments(spec, raw_arguments)
        if problem is not None:
            return failed({}, "INVALID_ARGUMENTS", problem)

        try:
            result = spec.handler(**arguments)
        except Exception:  # tool failures must never crash the agent loop
            return failed(arguments, "TOOL_FAILED", "Tool execution failed.")
        if not isinstance(result, dict):
            return failed(arguments, "TOOL_BAD_RESULT", "Tool returned an unexpected result type.")

        error = result.get("error")
        if error is None:
            return ToolExecution(name, arguments, result, "ok", call_id, raw, None)
        code = error.get("code") if isinstance(error, dict) else None
        return ToolExecution(
            name, arguments, result, "error", call_id, raw, code if isinstance(code, str) else "TOOL_ERROR"
        )

    @staticmethod
    def _parse_arguments(spec: ToolSpec, raw: str) -> tuple[dict[str, Any], str | None]:
        if not isinstance(raw, str) or len(raw) > MAX_ARGUMENT_CHARS:
            return {}, "Arguments are missing or too large."
        try:
            parsed = json.loads(raw) if raw.strip() else {}
        except ValueError:
            return {}, "Arguments are not valid JSON."
        if not isinstance(parsed, dict):
            return {}, "Arguments must be a JSON object."
        properties: dict[str, Any] = spec.parameters.get("properties", {})
        unknown = sorted(set(parsed) - set(properties))
        if unknown:
            return {}, f"Unexpected arguments: {', '.join(unknown)}."
        missing = [k for k in spec.parameters.get("required", []) if k not in parsed]
        if missing:
            return {}, f"Missing required arguments: {', '.join(missing)}."
        for key, value in parsed.items():
            if properties[key].get("type") == "string" and not isinstance(value, str):
                return {}, f"Argument '{key}' must be a string."
        return parsed, None


def build_default_registry(
    accounts: dict[str, dict[str, Any]] | None = None,
    regression_mode: RegressionMode = RegressionMode.NONE,
) -> ToolRegistry:
    handler = apply_tool_regression(
        lambda account_id: get_account_status(account_id, accounts), regression_mode
    )
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="get_account_status",
            description=(
                "Look up a Contoso Device Support customer account by ID and return its "
                "support tier, contract status, and replacement eligibility."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "account_id": {
                        "type": "string",
                        "description": "Account ID in the format ACCT-NNNN, e.g. ACCT-1042.",
                    }
                },
                "required": ["account_id"],
                "additionalProperties": False,
            },
            handler=handler,
        )
    )
    return registry
