"""View state per project on this machine: current frame and in/out (FR-PRJ-04 reopen
restores the view; FR-SEG-07 range).

Kept in `%LOCALAPPDATA%\\SAM3Roto\\view_state.json`, keyed by project folder, so the project
format does not change. Every propagation sends its in/out with the request, and the job's
settings snapshot records it.
"""

import json
from pathlib import Path
from typing import Any

from sam3roto.core.atomic import write_json_atomic
from sam3roto.perf.store import app_data_dir

KEEP = 50  # projects remembered


def state_path() -> Path:
    return app_data_dir() / "view_state.json"


def _read(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def load(folder: Path, path: Path | None = None) -> dict[str, Any]:
    """{"frame", "in", "out"} last saved for the project, or {}."""
    entry = _read(path or state_path()).get(str(folder.resolve()), {})
    return entry if isinstance(entry, dict) else {}


def save(folder: Path, state: dict[str, Any], path: Path | None = None) -> None:
    path = path or state_path()
    data = _read(path)
    key = str(folder.resolve())
    data.pop(key, None)
    data[key] = state  # most recent last
    while len(data) > KEEP:
        data.pop(next(iter(data)))
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(path, data)
