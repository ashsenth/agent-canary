import json
import logging
import re
from pathlib import Path

from fastapi.testclient import TestClient

from agent_canary.api.app import agent_provider, create_app
from agent_canary.shared.config import REPO_ROOT

from conftest import text, tool_call

TOKEN_LIKE = re.compile(r"eyJ[A-Za-z0-9_-]{10,}|Bearer\s+\S+")


def test_responses_and_logs_contain_no_tokens(make_agent, caplog):
    agent, model = make_agent(
        [tool_call("get_account_status", '{"account_id": "ACCT-1042"}'), text("Eligible. [POL-PREMIUM-001]")]
    )
    app = create_app()
    app.dependency_overrides[agent_provider] = lambda: (lambda: agent)
    with caplog.at_level(logging.DEBUG):
        response = TestClient(app).post("/agent/chat", json={"message": "Check ACCT-1042"})
    assert not TOKEN_LIKE.search(response.text)
    assert not TOKEN_LIKE.search(caplog.text)
    assert "tool_executed" in caplog.text  # logging is active, just free of secrets
    assert "accessToken" not in response.text and "api_key" not in response.text.lower()


def test_synthetic_data_is_marked_synthetic_and_contains_no_real_identifiers():
    for rel in ("data/synthetic/accounts.json", "data/knowledge/policies.json"):
        raw = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "synthetic" in json.loads(raw)["organization"].lower()
        assert not re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", raw), "no email addresses"
        assert not re.search(r"\b\d{3}[-. ]\d{3}[-. ]\d{4}\b", raw), "no phone numbers"
    accounts = json.loads((REPO_ROOT / "data/synthetic/accounts.json").read_text(encoding="utf-8"))["accounts"]
    assert {a["accountId"] for a in accounts} == {"ACCT-1042", "ACCT-2048"}
    assert all(set(a) == {"accountId", "supportTier", "contractStatus", "eligibleForReplacement"} for a in accounts)


def test_no_hardcoded_credentials_in_source():
    for path in (REPO_ROOT / "src").rglob("*.py"):
        assert not TOKEN_LIKE.search(path.read_text(encoding="utf-8")), path
