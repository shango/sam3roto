"""`splines/<obj>.json`: solved splines per object, internal pre-export format (PRD 8)."""

import json
from pathlib import Path
from typing import Any

import numpy as np

from sam3roto.core.atomic import write_json_atomic
from sam3roto.splines.pipeline import SolvedShape

SPLINES_VERSION = 1


def save(folder: Path, obj: str, shapes: list[SolvedShape], first_frame: int) -> Path:
    """Write shapes with frame indices converted to plate frame numbers."""
    data: dict[str, Any] = {
        "splines_version": SPLINES_VERSION,
        "obj": obj,
        "shapes": [
            {
                "id": s.id,
                "mode": s.mode,
                "first": s.first + first_frame,
                "last": s.last + first_frame,
                "point_count": s.point_count,
                "keys": [
                    {"frame": t + first_frame, "points": np.round(k, 4).tolist()}
                    for t, k in sorted(s.keys.items())
                ],
                "needs_key": [t + first_frame for t in s.needs_key],
                "metrics": s.metrics,
            }
            for s in shapes
        ],
    }
    path = folder / "splines" / f"{obj}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(path, data)
    return path


def load(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("splines_version") != SPLINES_VERSION:
        raise ValueError(f"{path}: unsupported splines_version {data.get('splines_version')}")
    return data
