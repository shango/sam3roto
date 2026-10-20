"""Per-machine app folders (PRD 12, 13)."""

import os
from pathlib import Path


def app_data_dir() -> Path:
    """`%LOCALAPPDATA%\\SAM3Roto` (on the Linux dev box: ~/.local/share/SAM3Roto)."""
    base = os.environ.get("LOCALAPPDATA")
    return (Path(base) if base else Path.home() / ".local" / "share") / "SAM3Roto"


def models_dir() -> Path:
    """Where the weights package and the Weights setup dialog put model weights (PRD 13)."""
    return app_data_dir() / "models"
