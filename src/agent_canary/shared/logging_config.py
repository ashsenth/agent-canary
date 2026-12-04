"""Application logging setup so agent_canary INFO logs are visible under uvicorn."""

from __future__ import annotations

import logging

_HANDLER_NAME = "agent_canary_console"
_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"


def configure_logging(level: str = "INFO", *, force: bool = True) -> None:
    """Idempotently attach a console handler to the ``agent_canary`` logger.

    With ``force=False`` an existing configuration (for example one chosen by the CLI)
    is left untouched. Log call sites must never include tokens, API keys, or
    Authorization headers.
    """
    logger = logging.getLogger("agent_canary")
    already = any(h.get_name() == _HANDLER_NAME for h in logger.handlers)
    if already and not force:
        return
    logger.setLevel(getattr(logging, str(level).upper(), logging.INFO))
    if not already:
        handler = logging.StreamHandler()
        handler.set_name(_HANDLER_NAME)
        handler.setFormatter(logging.Formatter(_FORMAT))
        logger.addHandler(handler)
