"""Deterministic account-status tool backed by synthetic data."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from agent_canary.shared.config import Settings
from agent_canary.shared.errors import DataError

_ACCOUNT_ID_PATTERN = re.compile(r"^ACCT-\d{4}$")
_REQUIRED_FIELDS = ("accountId", "supportTier", "contractStatus", "eligibleForReplacement")


def load_accounts(path: Path) -> dict[str, dict[str, Any]]:
    """Load and validate synthetic accounts keyed by accountId."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise DataError(f"Account data file not found: {path}") from None
    except (OSError, ValueError):
        raise DataError(f"Account data file could not be read: {path}") from None

    records = data.get("accounts") if isinstance(data, dict) else None
    if not isinstance(records, list) or not records:
        raise DataError("Account data must contain a non-empty 'accounts' list.")

    accounts: dict[str, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict):
            raise DataError("Each account record must be an object.")
        missing = [f for f in _REQUIRED_FIELDS if f not in record]
        if missing:
            raise DataError(f"Account record is missing fields: {', '.join(missing)}")
        if not all(isinstance(record[f], str) for f in _REQUIRED_FIELDS[:3]) or not isinstance(
            record["eligibleForReplacement"], bool
        ):
            raise DataError("Account record has fields of the wrong type.")
        if record["accountId"] in accounts:
            raise DataError(f"Duplicate account ID: {record['accountId']}")
        accounts[record["accountId"]] = {f: record[f] for f in _REQUIRED_FIELDS}
    return accounts


@lru_cache(maxsize=4)
def _default_accounts(path: str) -> dict[str, dict[str, Any]]:
    return load_accounts(Path(path))


def _error(code: str, message: str) -> dict[str, Any]:
    return {"error": {"code": code, "message": message}}


def get_account_status(
    account_id: str, accounts: dict[str, dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Return the synthetic account status or a structured error. Never fabricates data."""
    if not isinstance(account_id, str) or not _ACCOUNT_ID_PATTERN.fullmatch(account_id):
        return _error("INVALID_ACCOUNT_ID", "account_id must match the format ACCT-NNNN.")
    if accounts is None:
        accounts = _default_accounts(str(Settings().accounts_path))
    record = accounts.get(account_id)
    if record is None:
        return _error("ACCOUNT_NOT_FOUND", f"No account exists with ID {account_id}.")
    return dict(record)
