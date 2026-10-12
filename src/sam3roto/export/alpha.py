"""Per-object alpha EXR (PRD 10.2, FR-EXP-02): channel `A`, HALF, ZIP, plate windows."""

from pathlib import Path

import numpy as np

from sam3roto.io.exr import ExrChannels, Window, write_exr


def write_alpha(
    path: Path,
    coverage: np.ndarray,
    data_window: Window,
    display_window: Window,
    pixel_aspect: float = 1.0,
) -> None:
    write_exr(
        path,
        ExrChannels({"A": np.clip(coverage, 0.0, 1.0)}, {"A": "half"}),
        data_window,
        display_window,
        pixel_aspect,
        compression="zip",
    )
