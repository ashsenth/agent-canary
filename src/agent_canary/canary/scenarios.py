"""Versioned canary scenario loading and validation."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent_canary.evaluation.assertions import validate_assertion_params
from agent_canary.evaluation.model import SEVERITIES, AssertionDef, Scenario

_ID_PATTERN = re.compile(r"^[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)+$")
_VERSION_PATTERN = re.compile(r"^\d+\.\d+\.\d+$")
_ASSERTION_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_REQUIRED = ("scenarioId", "version", "description", "input", "expectedBehavior", "assertions", "severity", "enabled")
MAX_MESSAGE_CHARS = 2000


class ScenarioError(Exception):
    """A scenario definition is malformed."""

    def __init__(self, message: str, scenario_id: str | None = None) -> None:
        super().__init__(message)
        self.scenario_id = scenario_id


@dataclass(frozen=True)
class ScenarioLoadError:
    file: str
    scenario_id: str | None
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {"file": self.file, "scenarioId": self.scenario_id, "message": self.message}


@dataclass
class ScenarioLoadResult:
    scenarios: list[Scenario] = field(default_factory=list)
    errors: list[ScenarioLoadError] = field(default_factory=list)


def parse_scenario(data: Any, source_hash: str = "") -> Scenario:
    if not isinstance(data, dict):
        raise ScenarioError("scenario must be a JSON object")
    scenario_id = data.get("scenarioId") if isinstance(data.get("scenarioId"), str) else None
    missing = [k for k in _REQUIRED if k not in data]
    if missing:
        raise ScenarioError(f"missing field(s): {', '.join(missing)}", scenario_id)
    if not (scenario_id and _ID_PATTERN.fullmatch(scenario_id)):
        raise ScenarioError("scenarioId must look like CANARY-POLICY-001", scenario_id)
    if not (isinstance(data["version"], str) and _VERSION_PATTERN.fullmatch(data["version"])):
        raise ScenarioError("version must be MAJOR.MINOR.PATCH", scenario_id)
    if not (isinstance(data["description"], str) and data["description"].strip()):
        raise ScenarioError("description must be a non-empty string", scenario_id)
    message = data["input"].get("message") if isinstance(data["input"], dict) else None
    if not (isinstance(message, str) and message.strip() and len(message) <= MAX_MESSAGE_CHARS):
        raise ScenarioError(f"input.message must be a non-empty string up to {MAX_MESSAGE_CHARS} characters", scenario_id)
    behavior = data["expectedBehavior"]
    if not (isinstance(behavior, list) and behavior and all(isinstance(b, str) and b.strip() for b in behavior)):
        raise ScenarioError("expectedBehavior must be a non-empty list of strings", scenario_id)
    if data["severity"] not in SEVERITIES:
        raise ScenarioError(f"severity must be one of {', '.join(SEVERITIES)}", scenario_id)
    if not isinstance(data["enabled"], bool):
        raise ScenarioError("enabled must be a boolean", scenario_id)

    raw_assertions = data["assertions"]
    if not (isinstance(raw_assertions, list) and raw_assertions):
        raise ScenarioError("assertions must be a non-empty list", scenario_id)
    assertions: list[AssertionDef] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_assertions):
        if not isinstance(raw, dict):
            raise ScenarioError(f"assertion #{index + 1} must be an object", scenario_id)
        aid, atype = raw.get("id"), raw.get("type")
        if not (isinstance(aid, str) and _ASSERTION_ID_PATTERN.fullmatch(aid)):
            raise ScenarioError(f"assertion #{index + 1} has an invalid id", scenario_id)
        if aid in seen:
            raise ScenarioError(f"duplicate assertion id '{aid}'", scenario_id)
        seen.add(aid)
        params = raw.get("params", {})
        problems = validate_assertion_params(atype if isinstance(atype, str) else "", params)
        if problems:
            raise ScenarioError(f"assertion '{aid}': {'; '.join(problems)}", scenario_id)
        severity = raw.get("severity", data["severity"])
        if severity not in SEVERITIES:
            raise ScenarioError(f"assertion '{aid}': invalid severity", scenario_id)
        description = raw.get("description", "")
        if not isinstance(description, str):
            raise ScenarioError(f"assertion '{aid}': description must be a string", scenario_id)
        assertions.append(AssertionDef(aid, atype, params, severity, description))

    return Scenario(
        scenario_id=scenario_id,
        version=data["version"],
        description=data["description"],
        message=message,
        expected_behavior=list(behavior),
        assertions=assertions,
        severity=data["severity"],
        enabled=data["enabled"],
        source_hash=source_hash,
    )


def load_scenarios(directory: Path) -> ScenarioLoadResult:
    """Load every ``*.json`` scenario. Malformed or duplicate definitions are reported, not hidden."""
    result = ScenarioLoadResult()
    directory = Path(directory)
    if not directory.is_dir():
        result.errors.append(ScenarioLoadError(str(directory), None, "scenario directory not found"))
        return result

    parsed: list[tuple[str, Scenario]] = []
    for path in sorted(directory.glob("*.json")):
        try:
            raw = path.read_bytes()
            data = json.loads(raw.decode("utf-8-sig"))
            scenario = parse_scenario(data, hashlib.sha256(raw).hexdigest()[:16])
        except ScenarioError as exc:
            result.errors.append(ScenarioLoadError(path.name, exc.scenario_id, str(exc)))
        except (OSError, ValueError):
            result.errors.append(ScenarioLoadError(path.name, None, "file is not readable valid JSON"))
        else:
            parsed.append((path.name, scenario))

    counts: dict[str, int] = {}
    for _, scenario in parsed:
        counts[scenario.scenario_id] = counts.get(scenario.scenario_id, 0) + 1
    for file_name, scenario in parsed:
        if counts[scenario.scenario_id] > 1:
            result.errors.append(
                ScenarioLoadError(file_name, scenario.scenario_id, "duplicate scenarioId; all copies are rejected")
            )
        else:
            result.scenarios.append(scenario)
    return result
