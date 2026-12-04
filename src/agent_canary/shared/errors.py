"""Domain exceptions. Messages must never contain secrets or tokens.

Each error carries a stable ``code`` used in evidence records.
"""


class AgentCanaryError(Exception):
    """Base class for expected application errors."""

    code = "AGENT_CANARY_ERROR"


class ConfigurationError(AgentCanaryError):
    """Required configuration is missing or invalid."""

    code = "CONFIGURATION_ERROR"


class DataError(AgentCanaryError):
    """Synthetic data is missing or invalid."""

    code = "DATA_ERROR"


class PolicyNotFoundError(DataError):
    """A requested policy ID does not exist."""

    code = "POLICY_NOT_FOUND"


class ModelError(AgentCanaryError):
    """The model call failed."""

    code = "MODEL_ERROR"


class LiveNotAuthorizedError(AgentCanaryError):
    """A live (billable) model client was requested without explicit authorization."""

    code = "LIVE_NOT_AUTHORIZED"


class ModelAuthError(ModelError):
    """Authentication to the model endpoint failed."""

    code = "MODEL_AUTH_FAILED"


class ModelRateLimitError(ModelError):
    """The model endpoint rate-limited the request."""

    code = "MODEL_RATE_LIMITED"


class ModelUnavailableError(ModelError):
    """The model endpoint timed out or could not be reached."""

    code = "MODEL_UNAVAILABLE"


class ModelIncompleteError(ModelError):
    """The model response was incomplete or truncated (not a usable answer)."""

    code = "MODEL_INCOMPLETE"


class ModelRefusalError(ModelError):
    """The model refused to answer or the output was blocked."""

    code = "MODEL_REFUSAL"


class ModelResponseError(ModelError):
    """The model response was malformed or had an unexpected shape."""

    code = "MODEL_MALFORMED_RESPONSE"


class AgentLoopError(AgentCanaryError):
    """The agent could not complete (iteration limit or empty answer)."""

    code = "AGENT_LOOP_ERROR"


class EmptyResponseError(AgentLoopError):
    """The model produced neither text nor a tool call."""

    code = "MODEL_EMPTY_RESPONSE"


class ToolLoopLimitError(AgentLoopError):
    """The agent exceeded its tool-iteration or tool-call budget."""

    code = "AGENT_LOOP_LIMIT"
