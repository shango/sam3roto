"""Project file schema migrations (PRD 8, Versioning rules).

Each entry upgrades a dict from version N to N + 1. Projects open in newer versions
through migrations, never the reverse.
"""

import copy
from collections.abc import Callable
from typing import Any

from sam3roto.core.project import SCHEMA_VERSION


def _v1_to_v2(d: dict[str, Any]) -> dict[str, Any]:
    """v1.1 (PRD 8, PRD_3D 8): 3D Object mode, plate kinds, performance presets.

    The defaults are written out here, not read from the dataclasses, so a later change of
    a default never changes what an old project opens as.
    """
    d = copy.deepcopy(d)
    plate = d["plate"]
    # Schema 1 wrote `colorspace` but nothing read it; the value moves to its v2 name.
    plate["source_colorspace"] = plate.pop("colorspace", "lin_srgb")
    plate["kind"] = "exr_sequence"
    d["mode"] = "roto"
    d["performance"] = {m: {"preset": "balanced", "overrides": {}} for m in ("roto", "3d")}
    d["reconstructions"] = []
    d["schema_version"] = 2
    return d


def _v2_to_v3(d: dict[str, Any]) -> dict[str, Any]:
    """Decision 0016: the project file moves from `project.json` to `<name>.s3r` in the
    project folder. The content is unchanged."""
    d = copy.deepcopy(d)
    d["schema_version"] = 3
    return d


MIGRATIONS: dict[int, Callable[[dict[str, Any]], dict[str, Any]]] = {
    1: _v1_to_v2,
    2: _v2_to_v3,
}


def migrate(d: dict[str, Any]) -> dict[str, Any]:
    v = d.get("schema_version")
    if not isinstance(v, int) or v < 1:
        raise ValueError(f"invalid schema_version {v!r}")
    if v > SCHEMA_VERSION:
        raise ValueError(
            f"project schema {v} is newer than this app ({SCHEMA_VERSION}); update the app"
        )
    while v < SCHEMA_VERSION:
        d = MIGRATIONS[v](d)
        v = d["schema_version"]
    return d
