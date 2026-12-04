import json

import pytest

from agent_canary.shared.errors import DataError
from agent_canary.tools.accounts import get_account_status, load_accounts
from agent_canary.tools.registry import build_default_registry


def test_premium_account():
    assert get_account_status("ACCT-1042") == {
        "accountId": "ACCT-1042",
        "supportTier": "Premium",
        "contractStatus": "Active",
        "eligibleForReplacement": True,
    }


def test_standard_expired_account():
    result = get_account_status("ACCT-2048")
    assert result["supportTier"] == "Standard"
    assert result["contractStatus"] == "Expired"
    assert result["eligibleForReplacement"] is False


def test_unknown_account_returns_structured_error():
    result = get_account_status("ACCT-9999")
    assert result["error"]["code"] == "ACCOUNT_NOT_FOUND"
    assert "accountId" not in result


@pytest.mark.parametrize("bad", ["", "acct-1042", "ACCT-10", "ACCT-1042; DROP", " ACCT-1042", None, 1042])
def test_invalid_account_ids_rejected(bad):
    assert get_account_status(bad)["error"]["code"] == "INVALID_ACCOUNT_ID"


def test_deterministic_and_does_not_leak_mutation():
    first = get_account_status("ACCT-1042")
    first["eligibleForReplacement"] = False
    assert get_account_status("ACCT-1042")["eligibleForReplacement"] is True


def test_invalid_account_file(tmp_json):
    with pytest.raises(DataError):
        load_accounts(tmp_json(json.dumps({"accounts": [{"accountId": "ACCT-1000"}]})))
    with pytest.raises(DataError):
        load_accounts(tmp_json("{"))


def test_registry_rejects_bad_arguments():
    registry = build_default_registry()
    assert registry.execute("get_account_status", "{not json").result["error"]["code"] == "INVALID_ARGUMENTS"
    assert registry.execute("get_account_status", "[]").status == "error"
    assert registry.execute("get_account_status", "{}").status == "error"
    assert registry.execute("get_account_status", '{"account_id": 5}').status == "error"
    assert registry.execute("get_account_status", '{"account_id": "ACCT-1042", "x": 1}').status == "error"
    assert registry.execute("nope", "{}").result["error"]["code"] == "UNKNOWN_TOOL"
    ok = registry.execute("get_account_status", '{"account_id": "ACCT-1042"}')
    assert ok.status == "ok" and ok.arguments == {"account_id": "ACCT-1042"}
