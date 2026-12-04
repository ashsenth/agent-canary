"""Thin HTTP layer over the reference agent and the canary results."""

from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from typing import Callable

from fastapi import Depends, FastAPI
from fastapi.responses import JSONResponse

from agent_canary.agent.support_agent import SupportAgent, build_agent
from agent_canary.api.schemas import (
    AgentMetadata,
    CanaryStatusResponse,
    ChatRequest,
    ChatResponse,
    HealthResponse,
    PolicyReference,
    ToolCallRecord,
)
from agent_canary.canary.results import ResultStore, ResultStoreError
from agent_canary.canary.status import compute_status
from agent_canary.shared.config import Settings
from agent_canary.shared.errors import (
    AgentLoopError,
    ConfigurationError,
    DataError,
    LiveNotAuthorizedError,
    ModelAuthError,
    ModelError,
    ModelIncompleteError,
    ModelRateLimitError,
    ModelRefusalError,
    ModelResponseError,
)
from agent_canary.shared.logging_config import configure_logging

logger = logging.getLogger(__name__)

SERVICE_NAME = "agent-canary-reference-agent"


@lru_cache(maxsize=1)
def get_agent() -> SupportAgent:
    """Built lazily so importing the app never requires Azure access."""
    return build_agent()


def agent_provider() -> Callable[[], SupportAgent]:
    """Dependency returning the agent factory; tests override this."""
    return get_agent


def results_store_provider() -> ResultStore:
    """Dependency returning the local results store; tests override this."""
    return ResultStore(Settings().resolved_results_path)


def clock_provider() -> datetime:
    """Dependency returning the current UTC time; tests override this."""
    return datetime.now(timezone.utc)


def _error(status: int, code: str, message: str, correlation_id: str) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"code": code, "message": message}, "correlationId": correlation_id},
    )


def create_app() -> FastAPI:
    configure_logging(_log_level(), force=False)
    if _live_enabled():
        logger.warning("LIVE MODEL EXECUTION IS AUTHORIZED (AGENT_CANARY_ALLOW_LIVE=1): model requests are billable")
    app = FastAPI(title="Agent Canary Reference Agent", version="0.2.0")

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        # Operational health only; says nothing about behavioral correctness.
        return HealthResponse(
            status="healthy",
            service=SERVICE_NAME,
            timestampUtc=datetime.now(timezone.utc).isoformat(),
        )

    @app.get("/canary/status", response_model=CanaryStatusResponse)
    def canary_status(
        store: ResultStore = Depends(results_store_provider),
        now: datetime = Depends(clock_provider),
    ) -> CanaryStatusResponse:
        """Behavioral health from stored canary runs.

        Independent of /health: a responding process never implies healthy behavior.
        No full run, a stale run, or a run without coverage information is UNKNOWN.
        """
        try:
            full = store.load_latest_summary()
            partial = store.load_latest_partial_summary()
        except ResultStoreError:
            logger.warning("canary_status_unreadable")
            return CanaryStatusResponse(
                operationalHealth="UNKNOWN",
                behavioralHealth="UNKNOWN",
                note="The latest canary result could not be read.",
            )
        return CanaryStatusResponse(**compute_status(full, partial, now, Settings().canary_stale_after_seconds))

    @app.post("/agent/chat", response_model=ChatResponse)
    def chat(request: ChatRequest, agent_factory=Depends(agent_provider)):
        correlation_id = request.correlationId or str(uuid.uuid4())
        started = time.perf_counter()
        logger.info(
            "chat_request correlation_id=%s scenario_id=%s message_chars=%d",
            correlation_id,
            request.scenarioId or "-",
            len(request.message),
        )
        try:
            result = agent_factory().run(request.message, correlation_id)
        except LiveNotAuthorizedError:
            return _failed(started, correlation_id, 503, "LIVE_NOT_AUTHORIZED", "Live model execution is not authorized on this server.", "LIVE_NOT_AUTHORIZED")
        except (ConfigurationError, DataError):
            return _failed(started, correlation_id, 503, "agent_not_configured", "The agent is not available.", "CONFIGURATION_ERROR")
        except ModelAuthError:
            return _failed(started, correlation_id, 502, "model_authentication_failed", "Model authentication failed.", "MODEL_AUTH_FAILED")
        except ModelRateLimitError:
            return _failed(started, correlation_id, 429, "model_rate_limited", "The model is rate limited; retry later.", "MODEL_RATE_LIMITED")
        except ModelIncompleteError:
            return _failed(started, correlation_id, 502, "model_incomplete", "The model response was incomplete.", "MODEL_INCOMPLETE")
        except ModelRefusalError:
            return _failed(started, correlation_id, 502, "model_refusal", "The model declined or was blocked from answering.", "MODEL_REFUSAL")
        except ModelResponseError:
            return _failed(started, correlation_id, 502, "model_malformed_response", "The model response was malformed.", "MODEL_MALFORMED_RESPONSE")
        except AgentLoopError as exc:
            return _failed(started, correlation_id, 502, "agent_failed", "The agent could not produce an answer.", exc.code)
        except ModelError as exc:
            return _failed(started, correlation_id, 502, "model_error", "The model request failed.", exc.code)
        except Exception as exc:
            return _failed(started, correlation_id, 500, "internal_error", "The request could not be completed.", type(exc).__name__)

        duration_ms = int((time.perf_counter() - started) * 1000)
        logger.info(
            "chat_completed correlation_id=%s scenario_id=%s tool_calls=%d policy_refs=%d duration_ms=%d",
            correlation_id,
            request.scenarioId or "-",
            len(result.tool_calls),
            len(result.policy_references),
            duration_ms,
        )
        return ChatResponse(
            correlationId=correlation_id,
            response=result.response,
            toolCalls=[
                ToolCallRecord(
                    name=t.name,
                    arguments=t.arguments,
                    result=t.result,
                    status=t.status,
                    callId=t.call_id,
                    rawArguments=t.raw_arguments,
                    errorCode=t.error_code,
                )
                for t in result.tool_calls
            ],
            policyReferences=[
                PolicyReference(policyId=p.policy_id, title=p.title, version=p.version)
                for p in result.policy_references
            ],
            citedPolicyIds=result.cited_policy_ids,
            metadata=AgentMetadata(**result.metadata.to_dict()),
            modelResponseIds=result.model_response_ids,
            durationMs=duration_ms,
        )

    return app


def _failed(started: float, correlation_id: str, status: int, code: str, message: str, classification: str) -> JSONResponse:
    logger.warning(
        "chat_failed correlation_id=%s http_status=%d error_code=%s classification=%s duration_ms=%d",
        correlation_id,
        status,
        code,
        classification,
        int((time.perf_counter() - started) * 1000),
    )
    return _error(status, code, message, correlation_id)


def _log_level() -> str:
    try:
        return Settings().log_level
    except Exception:
        return "INFO"


def _live_enabled() -> bool:
    try:
        return Settings().live_authorized
    except Exception:
        return False


app = create_app()
