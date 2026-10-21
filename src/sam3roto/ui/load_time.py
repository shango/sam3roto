r"""How long SAM 3.1 took to load on this machine, so the guide line can say how long a click
waits (decision 0015 item 5). `%LOCALAPPDATA%\SAM3Roto\model_load.json`:
`{"version": 1, "seconds": 23.4}`. A missing or unreadable file means the default."""

import json
from pathlib import Path

from sam3roto.core.atomic import write_json_atomic
from sam3roto.core.paths import app_data_dir

DEFAULT_S = 30.0
VERSION = 1


def load_path() -> Path:
    return app_data_dir() / "model_load.json"


def expected() -> float:
    try:
        d = json.loads(load_path().read_text(encoding="utf-8"))
        return float(d["seconds"]) if d.get("version") == VERSION else DEFAULT_S
    except (OSError, ValueError, KeyError, TypeError):
        return DEFAULT_S


def remember(seconds: float) -> None:
    try:
        load_path().parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(load_path(), {"version": VERSION, "seconds": round(seconds, 1)})
    except OSError:  # an estimate only
        pass
