"""Model-frame cache: `cache/model_frames/<transform_hash>/%05d.jpg` (PRD 6, step 5).

Frame files are numbered from 0 in plate frame order. `meta.json` records the scale from
plate pixels to model pixels so prompts and masks map back exactly; it is written last,
so its presence means the cache is complete.
"""

import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from sam3roto.core.atomic import write_json_atomic
from sam3roto.io.model_input import JPEG_QUALITY, apply_lut, model_scale
from sam3roto.io.sequence import Sequence

JPEG_PARAMS = [
    cv2.IMWRITE_JPEG_QUALITY,
    JPEG_QUALITY,
    cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
    cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444,
]


@dataclass(frozen=True)
class ModelFrames:
    folder: Path
    first: int  # plate frame number of 00000.jpg
    count: int
    scale: float  # model px = plate px * scale
    width: int  # model frame size
    height: int

    def path(self, frame: int) -> Path:
        return self.folder / f"{frame - self.first:05d}.jpg"

    @classmethod
    def load(cls, folder: Path) -> "ModelFrames | None":
        meta = folder / "meta.json"
        if not meta.exists():
            return None
        d = json.loads(meta.read_text(encoding="utf-8"))
        return cls(folder=folder, **d)


def model_size(width: int, height: int, long_edge: int) -> tuple[tuple[int, int], float]:
    """Model frame (width, height) and the scale from plate px (PRD 6 step 5)."""
    scale = model_scale(width, height, long_edge)
    if scale < 1.0:
        return (round(width * scale), round(height * scale)), scale
    return (width, height), scale


def encode(half: np.ndarray, lut: np.ndarray, size: tuple[int, int]) -> bytes:
    """One model frame from a half plate frame: the PRD 6 table, the long-edge cap, JPEG."""
    img = apply_lut(half, lut)
    if (img.shape[1], img.shape[0]) != size:
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), JPEG_PARAMS)
    if not ok:
        raise OSError("JPEG encode failed")
    return buf.tobytes()


def build(
    seq: Sequence,
    rgb_source: str,
    gain: float,
    knee: float,
    long_edge: int,
    folder: Path,
    hold_missing: bool = False,
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    workers: int = 4,
) -> ModelFrames | None:
    """Write every model frame, in this thread's pool (the app's engine runs the same pass
    in a child process, with the viewer proxies: `plate_cache`). Returns None if cancelled.
    Reuses a complete cache and resumes a partial one."""
    from sam3roto.io.plate_cache import PassJob, run  # plate_cache imports this module

    total = seq.last - seq.first + 1
    done = 0

    def report(event: dict[str, Any]) -> None:
        nonlocal done
        if event.get("model"):
            done += 1
            if progress:
                progress(done, total)

    job = PassJob(
        pattern=seq.pattern,
        first=seq.first,
        last=seq.last,
        rgb_source=rgb_source,
        hold_missing=hold_missing,
        gain=gain,
        knee=knee,
        long_edge=long_edge,
        model_dir=str(folder),
        workers=workers,
    )
    run(job, report, stop=cancelled or (lambda: False))
    return ModelFrames.load(folder)


def window(mf: ModelFrames, lo: int, hi: int) -> Path:
    """A folder holding only plate frames lo..hi (inclusive), renumbered from 0.

    Used for chunked sessions. Files are hard links where the filesystem allows.
    """
    if lo == mf.first and hi == mf.first + mf.count - 1:
        return mf.folder
    out = mf.folder / f"win_{lo}_{hi}"
    if (out / "frames.json").exists():
        return out
    out.mkdir(exist_ok=True)
    for i, f in enumerate(range(lo, hi + 1)):
        dst = out / f"{i:05d}.jpg"
        if not dst.exists():
            try:
                os.link(mf.path(f), dst)
            except OSError:
                dst.write_bytes(mf.path(f).read_bytes())
    # `shot_first`: a window can open before the shot's meta.json exists (0015 item 6).
    write_json_atomic(
        out / "frames.json", {"first": lo, "count": hi - lo + 1, "shot_first": mf.first}
    )
    return out


def read(path: Path) -> np.ndarray:
    """Read a model frame as uint8 RGB."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise OSError(f"cannot read {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
