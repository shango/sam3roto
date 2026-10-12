"""`project.json` schema migrations (PRD 8, Versioning rules).

Each entry upgrades a dict from version N to N + 1. Projects open in newer versions
through migrations, never the reverse.
"""

from collections.abc import Callable
from typing import Any

from sam3roto.core.project import SCHEMA_VERSION

MIGRATIONS: dict[int, Callable[[dict[str, Any]], dict[str, Any]]] = {}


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
