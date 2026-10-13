"""Job settings snapshot and hash (PERFORMANCE 2, FR-PRF-06).

A snapshot is written before a job starts (`masks.sqlite` `jobs.params`, or a 3D
reconstruction's manifest) and never edited. Its hash covers the mode and the
output-affecting (project-level) settings only, so it names what the result depends on:
two jobs with the same hash, inputs, model and GPU give the same output (NFR-09), whatever
their speed-only settings.
"""

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from sam3roto.perf.schema import BY_KEY

SNAPSHOT_VERSION = 1


def settings_hash(mode: str, settings: Mapping[str, Any]) -> str:
    out = {k: v for k, v in settings.items() if k not in BY_KEY or BY_KEY[k].output_affecting}
    canon = json.dumps({"mode": mode, "settings": out}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]


def snapshot(
    mode: str, settings: Mapping[str, Any], versions: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """The full effective settings of a job, plus app, model, torch, driver and GPU versions
    as the caller knows them (`perf` never imports torch)."""
    return {
        "snapshot_version": SNAPSHOT_VERSION,
        "mode": mode,
        "settings_hash": settings_hash(mode, settings),
        "settings": dict(sorted(settings.items())),
        "versions": dict(sorted((versions or {}).items())),
    }
