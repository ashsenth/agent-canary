"""Run the Agent Canary CLI without installing the package: python scripts/run_canary.py <command>."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_canary.canary.__main__ import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
