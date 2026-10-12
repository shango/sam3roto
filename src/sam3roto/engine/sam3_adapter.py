"""SAM 3.1 adapter (Windows + CUDA). Implemented in Phase B3 after the M0 spike.

Must follow `docs/sam3_api_notes.md`. Only this module imports torch and sam3, and it
imports sam3 through `sam3roto.engine.sam3_compat.load_model_builder` (import shims).
"""

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from sam3roto.engine.adapter import Direction, FrameMasks, MaskResult


class Sam31Adapter:
    def __init__(self) -> None:
        raise NotImplementedError(
            "Sam31Adapter is built on the GPU box (BUILD_PLAN B3); use --adapter fake"
        )

    def info(self) -> dict[str, object]: ...
    def open(self, frames_dir: Path, frame_count: int) -> None: ...
    def add_points(
        self, frame: int, obj: str, pts: list[tuple[float, float]], labels: list[int]
    ) -> MaskResult: ...
    def add_box(
        self, frame: int, obj: str, box: tuple[float, float, float, float]
    ) -> MaskResult: ...
    def add_concept(self, frame: int, text: str, score_threshold: float) -> list[MaskResult]: ...
    def rename_object(self, old: str, new: str) -> None: ...
    def add_mask(self, frame: int, obj: str, mask: np.ndarray) -> None: ...
    def propagate(
        self, start: int, end: int, direction: Direction, objs: list[str] | None
    ) -> Iterator[FrameMasks]: ...
    def remove_object(self, obj: str) -> None: ...
    def close(self) -> None: ...
