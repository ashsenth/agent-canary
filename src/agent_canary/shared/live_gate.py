"""Default-deny gate for live (billable) model execution.

Live execution is allowed only when AGENT_CANARY_ALLOW_LIVE is exactly "1".
A configured endpoint, deployment, or Azure login never implies authorization.
"""

from __future__ import annotations

from agent_canary.shared.errors import LiveNotAuthorizedError

LIVE_ENV_VAR = "AGENT_CANARY_ALLOW_LIVE"


def is_live_authorized(value: object) -> bool:
    """True only for the exact string "1" (surrounding whitespace ignored)."""
    return isinstance(value, str) and value.strip() == "1"


def require_live_authorization(value: object) -> None:
    """Raise LiveNotAuthorizedError unless live execution was explicitly enabled."""
    if not is_live_authorized(value):
        raise LiveNotAuthorizedError("Live model execution is not authorized.")
