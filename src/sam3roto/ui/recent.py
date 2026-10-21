"""Recent projects on this machine (File > Open recent, FR-PRJ-04 reopen; owner, 2026-10-21).

Kept in `%LOCALAPPDATA%\\SAM3Roto\\recent_projects.json` as
`{"version": 1, "projects": [folder, ...]}`, most recent first. A file this version cannot
read counts as an empty list. Folders are stored as absolute paths, as the artist reached
them (a mapped drive stays a drive letter); two spellings of one folder count as one.
"""

import json
import os
from pathlib import Path

from sam3roto.core.atomic import write_json_atomic
from sam3roto.core.paths import app_data_dir

VERSION = 1
KEEP = 10  # projects listed


def recent_path() -> Path:
    return app_data_dir() / "recent_projects.json"


def same(a: Path, b: Path) -> bool:
    """One folder, however it was spelled (case on Windows, `..`, a trailing slash)."""
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def load(path: Path | None = None) -> list[Path]:
    """The recent project folders, most recent first."""
    try:
        data = json.loads((path or recent_path()).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(data, dict) or data.get("version") != VERSION:
        return []
    items = data.get("projects")
    if not isinstance(items, list):
        return []
    return [Path(p) for p in items if isinstance(p, str)][:KEEP]


def _write(folders: list[Path], path: Path) -> None:
    """The list is a convenience: a write that fails never stops a project opening."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(path, {"version": VERSION, "projects": [str(f) for f in folders]})
    except OSError:
        pass


def add(folder: Path, path: Path | None = None) -> list[Path]:
    """Put `folder` first (the project just opened); returns the new list."""
    path = path or recent_path()
    folder = Path(os.path.abspath(folder))
    folders = [folder, *(f for f in load(path) if not same(f, folder))][:KEEP]
    _write(folders, path)
    return folders


def remove(folder: Path, path: Path | None = None) -> list[Path]:
    path = path or recent_path()
    folders = [f for f in load(path) if not same(f, folder)]
    _write(folders, path)
    return folders


def clear(path: Path | None = None) -> None:
    _write([], path or recent_path())
