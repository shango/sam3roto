"""`SamAdapter`: the only code that talks to sam3 (PRD 7, decision 0007).

Coordinates in and out are model-frame pixels. Frame arguments are session indices
(0-based within the folder passed to `open`); the engine maps plate frames to indices.
SAM integer object IDs are the adapter's business; the engine uses app IDs (`obj_0001`).
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np

Direction = Literal["fwd", "bwd"]


@dataclass
class MaskResult:
    obj: str
    mask: np.ndarray  # (H, W) bool, model-frame resolution
    logits: np.ndarray | None = None  # low-resolution logits covering the whole frame
    score: float | None = None
    seeded: bool = False  # a prompt that started from the mask on screen (0012 item 3)


@dataclass
class FrameMasks:
    frame: int  # session index
    masks: list[MaskResult]


class AdapterOOM(RuntimeError):
    """CUDA out of memory inside the adapter. The engine frees the session and retries."""


class SamAdapter(Protocol):
    def open(self, frames_dir: Path, frame_count: int) -> None: ...

    def add_points(
        self,
        frame: int,
        obj: str,
        pts: list[tuple[float, float]],
        labels: list[int],
        base: np.ndarray | None = None,
        neighbours: Sequence[np.ndarray] = (),
    ) -> MaskResult:
        """Replace `obj`'s point prompts on `frame` with `pts` (1 = positive, 0 = negative).
        `base` is the mask on screen there (decision 0012 item 3): when `frame` holds no
        prompt of `obj` yet, the prompt starts from it (seed clicks as a window restart,
        with `neighbours` as in `add_mask`) and `pts` go on top; later calls on the frame
        keep that start and replace only `pts`."""
        ...

    def add_box(self, frame: int, obj: str, box: tuple[float, float, float, float]) -> MaskResult:
        """Box prompt as (x0, y0, x1, y1) for this one object."""
        ...

    def add_concept(self, frame: int, text: str, score_threshold: float) -> list[MaskResult]:
        """One result per detected instance. `MaskResult.obj` is an adapter-chosen key the
        engine re-maps to new app IDs via `rename_object`."""
        ...

    def rename_object(self, old: str, new: str) -> None: ...

    def add_mask(
        self,
        frame: int,
        obj: str,
        mask: np.ndarray,
        concept: str | None = None,
        neighbours: Sequence[np.ndarray] = (),
    ) -> None:
        """Carry `obj` into a new window from its mask on the restart frame. `concept` is
        the text prompt that created it, if it is still tracked by that text (decision
        0007); None for clicked, boxed and corrected objects. `neighbours` are the other
        objects' masks on that frame, any group (decision 0010 item 1)."""
        ...

    def passes(self, objs: list[str]) -> list[list[str]]:
        """Split `objs` into the propagation passes this session needs, in order. Each
        `propagate` call takes the objects of one pass."""
        ...

    def propagate(
        self, start: int, end: int, direction: Direction, objs: list[str] | None
    ) -> Iterator[FrameMasks]:
        """Yield masks frame by frame from `start` towards `end` (inclusive)."""
        ...

    def remove_object(self, obj: str) -> None: ...

    def capabilities(self) -> dict[str, Any]:
        """PERFORMANCE 10: GPU, versions, kernels; `kernels` names capabilities the
        schema gates on (FR-PRF-03). Must not wait for the model to load."""
        ...

    def configure(self, settings: dict[str, Any]) -> None:
        """Apply `next_job` tracker settings (schema keys) before the next request."""
        ...

    def release(self) -> None:
        """Free weights and CUDA cache (PRF-G02 arbiter). NotImplementedError if the
        adapter cannot yet do it without stopping the engine."""
        ...

    def close(self) -> None: ...

    def info(self) -> dict[str, object]:
        """Model version, GPU name, VRAM used/total for `engine.status`."""
        ...
