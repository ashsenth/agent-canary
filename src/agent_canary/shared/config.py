"""Centralized, environment-based configuration."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from agent_canary.shared.live_gate import is_live_authorized

REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Settings read from AGENT_CANARY_* environment variables or a local .env file."""

    model_config = SettingsConfigDict(
        env_prefix="AGENT_CANARY_", env_file=".env", extra="ignore"
    )

    # OpenAI-compatible Foundry endpoint, e.g. https://<resource>.services.ai.azure.com/openai/v1/
    foundry_endpoint: str | None = None
    foundry_deployment: str = "agent-canary-gpt41-mini"
    foundry_token_scope: str = "https://ai.azure.com"

    model_timeout_seconds: float = 30.0
    model_max_retries: int = 2
    max_output_tokens: int = 800
    max_tool_iterations: int = 5
    max_tool_calls: int = 8

    data_dir: Path = REPO_ROOT / "data"
    scenarios_dir: Path = REPO_ROOT / "scenarios"
    results_path: Path = REPO_ROOT / "artifacts" / "results"

    # "none" (healthy, default), "grounding", or "tool-output". Changing it needs an app restart.
    regression_mode: str = "none"
    log_level: str = "INFO"

    # Live (billable) model execution is denied unless this is exactly "1" (AGENT_CANARY_ALLOW_LIVE).
    allow_live: str = ""

    # A canary result older than this is not presented as proof of current health.
    canary_stale_after_seconds: int = 86400

    @property
    def live_authorized(self) -> bool:
        return is_live_authorized(self.allow_live)

    @property
    def policies_path(self) -> Path:
        return self.data_dir / "knowledge" / "policies.json"

    @property
    def accounts_path(self) -> Path:
        return self.data_dir / "synthetic" / "accounts.json"

    @property
    def resolved_results_path(self) -> Path:
        """Relative result paths (as in .env.example) are anchored at the repository root."""
        path = Path(self.results_path)
        return path if path.is_absolute() else REPO_ROOT / path
