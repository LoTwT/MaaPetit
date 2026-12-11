from __future__ import annotations

from typing import Any

from maapetit.agent.file_io import read_json, write_json
from maapetit.paths import app_root

ROOT = app_root()
STATE_PATH = ROOT / "config" / "account_state.json"


def load_account_state() -> dict[str, Any]:
    data = read_json(STATE_PATH, default={"current_uid": None, "accounts": {}})
    return dict(data) if isinstance(data, dict) else {"current_uid": None, "accounts": {}}


def save_account_state(state: dict[str, Any]) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_json(STATE_PATH, state)
