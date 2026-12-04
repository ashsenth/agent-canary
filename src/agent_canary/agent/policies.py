"""Local synthetic policy knowledge: loading and validation. All policies are supplied to the agent."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_canary.shared.errors import DataError, PolicyNotFoundError


@dataclass(frozen=True)
class Policy:
    policy_id: str
    title: str
    version: str
    content: str


def load_policies(path: Path) -> list[Policy]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise DataError(f"Policy file not found: {path}") from None
    except (OSError, ValueError):
        raise DataError(f"Policy file could not be read: {path}") from None

    records = data.get("policies") if isinstance(data, dict) else None
    if not isinstance(records, list) or not records:
        raise DataError("Policy data must contain a non-empty 'policies' list.")

    policies: list[Policy] = []
    seen: set[str] = set()
    for record in records:
        if not isinstance(record, dict):
            raise DataError("Each policy record must be an object.")
        values: dict[str, Any] = {}
        for key in ("policyId", "title", "version", "content"):
            value = record.get(key)
            if not isinstance(value, str) or not value.strip():
                raise DataError(f"Policy record has a missing or invalid '{key}'.")
            values[key] = value
        if values["policyId"] in seen:
            raise DataError(f"Duplicate policy ID: {values['policyId']}")
        seen.add(values["policyId"])
        policies.append(
            Policy(values["policyId"], values["title"], values["version"], values["content"])
        )
    return policies


class PolicyStore:
    def __init__(self, policies: list[Policy]) -> None:
        self._policies = list(policies)
        self._by_id = {p.policy_id: p for p in self._policies}

    @classmethod
    def from_file(cls, path: Path) -> "PolicyStore":
        return cls(load_policies(path))

    def all(self) -> list[Policy]:
        return list(self._policies)

    def get(self, policy_id: str) -> Policy:
        try:
            return self._by_id[policy_id]
        except KeyError:
            raise PolicyNotFoundError(f"Unknown policy ID: {policy_id}") from None
