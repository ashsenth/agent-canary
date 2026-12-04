from __future__ import annotations

# The isolation guard must be installed before anything else is imported, so it is active
# during test collection as well as execution.
import _isolation

_isolation.install()

import logging
from pathlib import Path
from typing import Any

import pytest

from agent_canary.agent.policies import PolicyStore
from agent_canary.agent.support_agent import SupportAgent
from agent_canary.shared.config import Settings
from agent_canary.shared.model_client import ModelResult, ToolCallRequest
from agent_canary.tools.accounts import load_accounts
from agent_canary.tools.registry import build_default_registry


class FakeModelClient:
    """Scripted model: returns queued results (or raises queued exceptions) and records requests."""

    def __init__(self, script: list[ModelResult | Exception]) -> None:
        self.script = list(script)
        self.requests: list[dict[str, Any]] = []

    def generate(self, *, instructions, input_items, tools):
        self.requests.append(
            {"instructions": instructions, "input_items": list(input_items), "tools": tools}
        )
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def text(value: str) -> ModelResult:
    return ModelResult(output_text=value)


def tool_call(name: str, arguments: str, call_id: str = "call_1") -> ModelResult:
    return ModelResult(output_text="", tool_calls=(ToolCallRequest(call_id, name, arguments),))


@pytest.fixture(autouse=True)
def _fail_on_unexpected_external_access():
    """Fail a test that tried to reach the network/Azure/OpenAI, even if the error was swallowed."""
    before, expected_before = len(_isolation.BLOCKED_ATTEMPTS), _isolation.EXPECTED_COUNT
    yield
    new = len(_isolation.BLOCKED_ATTEMPTS) - before
    expected = _isolation.EXPECTED_COUNT - expected_before
    if new > expected:
        pytest.fail(f"Unexpected external access attempt(s) blocked: {_isolation.BLOCKED_ATTEMPTS[before:]}")


def pytest_terminal_summary(terminalreporter):
    total, expected = len(_isolation.BLOCKED_ATTEMPTS), _isolation.EXPECTED_COUNT
    terminalreporter.write_line(
        f"isolation guard: {total} external/live attempt(s) blocked "
        f"({expected} provoked deliberately by guard self-tests, {total - expected} unexpected); "
        f"guard installed before collection: {_isolation.INSTALLED_BEFORE_TEST_MODULES}"
    )


@pytest.fixture(autouse=True)
def _isolate_logging_state():
    """configure_logging mutates the process-wide 'agent_canary' logger; keep tests independent."""
    logger = logging.getLogger("agent_canary")
    level, handlers = logger.level, list(logger.handlers)
    yield
    logger.setLevel(level)
    logger.handlers[:] = handlers


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None)


@pytest.fixture
def make_agent(settings):
    def _make(script, max_iterations: int = 5) -> tuple[SupportAgent, FakeModelClient]:
        model = FakeModelClient(script)
        agent = SupportAgent(
            model,
            PolicyStore.from_file(settings.policies_path),
            build_default_registry(load_accounts(settings.accounts_path)),
            max_iterations,
        )
        return agent, model

    return _make


@pytest.fixture
def tmp_json(tmp_path: Path):
    def _write(content: str, name: str = "data.json") -> Path:
        path = tmp_path / name
        path.write_text(content, encoding="utf-8")
        return path

    return _write
