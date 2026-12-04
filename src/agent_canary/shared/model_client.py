"""Model client abstraction and the Microsoft Foundry (OpenAI Responses API) implementation."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Protocol

import openai
from openai import OpenAI

from agent_canary.shared.auth import TokenProvider
from agent_canary.shared.config import Settings
from agent_canary.shared.errors import (
    LiveNotAuthorizedError,
    ModelAuthError,
    ModelError,
    ModelIncompleteError,
    ModelRateLimitError,
    ModelRefusalError,
    ModelResponseError,
    ModelUnavailableError,
)
from agent_canary.shared.live_gate import require_live_authorization

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolCallRequest:
    call_id: str
    name: str
    arguments: str  # raw JSON string exactly as produced by the model

    def as_input_item(self) -> dict[str, Any]:
        return {
            "type": "function_call",
            "call_id": self.call_id,
            "name": self.name,
            "arguments": self.arguments,
        }


@dataclass(frozen=True)
class ModelResult:
    output_text: str
    tool_calls: tuple[ToolCallRequest, ...] = ()
    response_id: str | None = None


class ModelClient(Protocol):
    """Interface the agent depends on. Tests supply a fake implementation."""

    def generate(
        self,
        *,
        instructions: str,
        input_items: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelResult: ...


ClientFactory = Callable[..., Any]


def _default_client_factory(*, base_url: str, api_key: str, timeout: float, max_retries: int) -> Any:
    # Defense in depth: the real SDK client is never built unless live execution is authorized.
    require_live_authorization(Settings().allow_live)
    return OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=max_retries)


class FoundryModelClient:
    """Calls the Foundry deployment through the OpenAI Responses API.

    A fresh Entra token is requested from the token provider on every call
    (the provider caches and refreshes it), and the SDK client is rebuilt
    whenever the token changes so long-running sessions keep working.
    """

    def __init__(
        self,
        *,
        endpoint: str,
        deployment: str,
        token_provider: TokenProvider,
        live_authorized: bool,
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        max_output_tokens: int = 800,
        client_factory: ClientFactory = _default_client_factory,
    ) -> None:
        # The construction boundary of every billable client: no authorization, no object.
        if live_authorized is not True:
            raise LiveNotAuthorizedError("Live model execution is not authorized.")
        self._endpoint = endpoint
        self._deployment = deployment
        self._token_provider = token_provider
        self._timeout = timeout_seconds
        self._max_retries = max_retries
        self._max_output_tokens = max_output_tokens
        self._client_factory = client_factory
        self._client: Any = None
        self._client_token: str | None = None

    def generate(
        self,
        *,
        instructions: str,
        input_items: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelResult:
        try:
            try:
                response = self._call(False, instructions, input_items, tools)
            except openai.AuthenticationError:
                # Token may have been revoked or expired early; refresh once.
                response = self._call(True, instructions, input_items, tools)
        except (openai.AuthenticationError, openai.PermissionDeniedError) as exc:
            logger.warning("Model authentication failed (status %s)", exc.status_code)
            raise ModelAuthError("Model authentication failed.") from None
        except openai.RateLimitError:
            logger.warning("Model request was rate limited")
            raise ModelRateLimitError("Model request was rate limited.") from None
        except (openai.APITimeoutError, openai.APIConnectionError):
            logger.warning("Model endpoint timed out or was unreachable")
            raise ModelUnavailableError("Model endpoint is unavailable.") from None
        except openai.APIStatusError as exc:
            logger.warning("Model returned an error (status %s)", exc.status_code)
            raise ModelError("Model returned an error.") from None
        except openai.OpenAIError as exc:
            logger.warning("Model call failed (%s)", type(exc).__name__)
            raise ModelError("Model call failed.") from None
        return self._normalize(response)

    def _call(
        self,
        force_refresh: bool,
        instructions: str,
        input_items: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> Any:
        token = self._token_provider.get_token(force_refresh=force_refresh)
        if self._client is None or token != self._client_token:
            self._client = self._client_factory(
                base_url=self._endpoint,
                api_key=token,
                timeout=self._timeout,
                max_retries=self._max_retries,
            )
            self._client_token = token
        return self._client.responses.create(
            model=self._deployment,
            instructions=instructions,
            input=input_items,
            tools=tools,
            max_output_tokens=self._max_output_tokens,
        )

    @staticmethod
    def _normalize(response: Any) -> ModelResult:
        status = getattr(response, "status", None)
        if status == "incomplete":
            reason = getattr(getattr(response, "incomplete_details", None), "reason", None)
            if reason == "content_filter":
                raise ModelRefusalError("Model output was blocked by a content filter.")
            raise ModelIncompleteError(f"Model response was incomplete ({reason or 'unknown reason'}).")
        if status in ("failed", "cancelled"):
            raise ModelResponseError(f"Model response status was '{status}'.")

        output = getattr(response, "output", None)
        if output is None:
            output = []
        if not isinstance(output, (list, tuple)):
            raise ModelResponseError("Model response output was not a list.")

        calls: list[ToolCallRequest] = []
        refused = False
        for item in output:
            item_type = getattr(item, "type", None)
            if item_type == "function_call":
                call_id = getattr(item, "call_id", None)
                name = getattr(item, "name", None)
                arguments = getattr(item, "arguments", None)
                if not (
                    isinstance(call_id, str)
                    and call_id
                    and isinstance(name, str)
                    and name
                    and isinstance(arguments, str)
                ):
                    raise ModelResponseError("Model returned a malformed function_call item.")
                calls.append(ToolCallRequest(call_id=call_id, name=name, arguments=arguments))
            elif item_type == "message":
                for part in getattr(item, "content", None) or []:
                    if getattr(part, "type", None) == "refusal":
                        refused = True

        text = getattr(response, "output_text", "") or ""
        if refused and not calls:
            raise ModelRefusalError("Model refused to answer.")
        response_id = getattr(response, "id", None)
        return ModelResult(
            output_text=text if isinstance(text, str) else "",
            tool_calls=tuple(calls),
            response_id=response_id if isinstance(response_id, str) else None,
        )
