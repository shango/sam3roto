"""Model-frame cache: `cache/model_frames/<transform_hash>/%05d.jpg` (PRD 6, step 5).

Frame files are numbered from 0 in plate frame order. `meta.json` records the scale from
plate pixels to model pixels so prompts and masks map back exactly; it is written last,
so its presence means the cache is complete.
"""

import json
import os
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from sam3roto.core.atomic import write_json_atomic
from sam3roto.io.exr import read_rgb
from sam3roto.io.model_input import JPEG_QUALITY, apply_lut, model_lut, model_scale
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
    """Write every model frame. Returns None if cancelled. Reuses a complete cache."""
    done = ModelFrames.load(folder)
    if done is not None:
        return done
    folder.mkdir(parents=True, exist_ok=True)
    frames = list(range(seq.first, seq.last + 1))
    lut = model_lut(gain, knee)

    def one(i: int) -> tuple[float, int, int]:
        rgb = read_rgb(seq.resolve(frames[i], hold_missing), rgb_source, "half")
        h, w = rgb.shape[:2]
        scale = model_scale(w, h, long_edge)
        img = apply_lut(rgb, lut)
        if scale < 1.0:
            size = (round(w * scale), round(h * scale))
            img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), JPEG_PARAMS)
        if not ok:
            raise OSError(f"JPEG encode failed for frame {frames[i]}")
        (folder / f"{i:05d}.jpg").write_bytes(buf.tobytes())
        return scale, img.shape[1], img.shape[0]

    results: list[tuple[float, int, int]] = []
    # Bounded window of in-flight frames so cancel stays responsive.
    with ThreadPoolExecutor(workers) as pool:
        pending: deque[Future[tuple[float, int, int]]] = deque()
        nxt = 0
        while len(results) < len(frames):
            while nxt < len(frames) and len(pending) < workers * 2:
                pending.append(pool.submit(one, nxt))
                nxt += 1
            results.append(pending.popleft().result())
            if progress:
                progress(len(results), len(frames))
            if cancelled and cancelled():
                for fut in pending:
                    fut.cancel()
                return None
    sizes = {r[1:] for r in results}
    if len(sizes) != 1:
        raise ValueError(f"plate frames differ in size: {sorted(sizes)}")
    scale, width, height = results[0]
    mf = ModelFrames(folder, seq.first, len(frames), scale, width, height)
    meta = {k: v for k, v in asdict(mf).items() if k != "folder"}
    write_json_atomic(folder / "meta.json", meta)
    return mf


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
    write_json_atomic(out / "frames.json", {"first": lo, "count": hi - lo + 1})
    return out


def read(path: Path) -> np.ndarray:
    """Read a model frame as uint8 RGB."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise OSError(f"cannot read {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
