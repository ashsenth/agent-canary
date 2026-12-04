"""Local JSON persistence for canary results (no database, no cloud storage)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class ResultStoreError(Exception):
    """Stored results are unreadable or a name is unsafe."""


def _safe(name: str) -> str:
    if not isinstance(name, str) or not _SAFE_NAME.fullmatch(name) or ".." in name:
        raise ResultStoreError("Unsafe result name.")
    return name


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


class ResultStore:
    """Layout::

        <root>/runs/<runId>/<scenarioId>.json   one evidence file per scenario execution
        <root>/runs/<runId>/summary.json        run summary
        <root>/latest.json                      pointer to the newest FULL-coverage run
        <root>/latest-partial.json              pointer to the newest targeted (partial) run
        <root>/baselines/<baselineId>.json
        <root>/recoveries/<recoveryId>.json
    """

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def save_scenario_result(self, run_id: str, evidence: dict[str, Any]) -> Path:
        path = self.root / "runs" / _safe(run_id) / f"{_safe(evidence['scenarioId'])}.json"
        _write_json(path, evidence)
        return path

    def save_run_summary(self, summary: dict[str, Any]) -> Path:
        """Write the run summary. Only a complete (full-coverage) run becomes the canonical latest."""
        run_id = _safe(summary["runId"])
        path = self.root / "runs" / run_id / "summary.json"
        _write_json(path, summary)
        pointer = {"runId": run_id, "timestampUtc": summary["timestampUtc"]}
        complete = bool((summary.get("coverage") or {}).get("complete"))
        _write_json(self.root / ("latest.json" if complete else "latest-partial.json"), pointer)
        return path

    def load_run_summary(self, run_id: str) -> dict[str, Any]:
        return self._read(self.root / "runs" / _safe(run_id) / "summary.json")

    def load_latest_summary(self) -> dict[str, Any] | None:
        """The newest FULL-coverage run summary, or None. Raises ResultStoreError if corrupt."""
        return self._load_pointer("latest.json")

    def load_latest_partial_summary(self) -> dict[str, Any] | None:
        """The newest targeted (partial-coverage) run summary, or None."""
        return self._load_pointer("latest-partial.json")

    def _load_pointer(self, name: str) -> dict[str, Any] | None:
        pointer = self.root / name
        if not pointer.exists():
            return None
        latest = self._read(pointer)
        run_id = latest.get("runId") if isinstance(latest, dict) else None
        return self.load_run_summary(run_id) if isinstance(run_id, str) else self._corrupt()

    def save_baseline(self, baseline: dict[str, Any]) -> Path:
        path = self.root / "baselines" / f"{_safe(baseline['baselineId'])}.json"
        _write_json(path, baseline)
        return path

    def save_recovery(self, report: dict[str, Any]) -> Path:
        path = self.root / "recoveries" / f"{_safe(report['recoveryId'])}.json"
        _write_json(path, report)
        return path

    @staticmethod
    def _corrupt() -> Any:
        raise ResultStoreError("Stored result is corrupt.")

    @staticmethod
    def _read(path: Path) -> dict[str, Any]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise ResultStoreError("Stored result could not be read.") from None
        if not isinstance(data, dict):
            raise ResultStoreError("Stored result has an unexpected shape.")
        return data
