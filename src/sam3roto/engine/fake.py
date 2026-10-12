"""Deterministic stand-in for SAM 3.1 so the engine runs without a GPU.

With ground truth (`gt.npz` from tools/make_synthetic.py) a positive click inside the GT
object returns the GT mask and propagation returns GT masks. Without ground truth a click
flood-fills a similar-colour region and propagation carries the last mask forward.
"""

import json
import time
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from sam3roto.engine.adapter import AdapterOOM, Direction, FrameMasks, MaskResult
from sam3roto.io.model_frames import read


class FakeSamAdapter:
    def __init__(
        self, gt: Path | None = None, delay: float = 0.0, oom_over: int | None = None
    ) -> None:
        self.gt_plate = np.load(gt)["masks"] if gt else None  # (T, H, W) bool, plate res
        self.delay = delay
        self.oom_over = oom_over  # simulate OOM when a session has more frames than this
        self.frames_dir: Path | None = None
        self.first = 0  # shot index of session index 0
        self.count = 0
        self.objs: dict[str, np.ndarray] = {}  # last known mask per object
        self.gt_objs: set[str] = set()
        self._gt: np.ndarray | None = None

    def info(self) -> dict[str, object]:
        return {"model": "fake", "gpu": "none", "vram_used": 0, "vram_total": 0}

    def open(self, frames_dir: Path, frame_count: int) -> None:
        if self.oom_over is not None and frame_count > self.oom_over:
            raise AdapterOOM(f"simulated OOM for {frame_count} frames")
        self.frames_dir, self.count = frames_dir, frame_count
        # Window folders (see io.model_frames.window) record their first plate frame.
        meta = frames_dir / "frames.json"
        self.first = 0
        if meta.exists():
            shot_first = json.loads((frames_dir.parent / "meta.json").read_text())["first"]
            self.first = json.loads(meta.read_text())["first"] - shot_first
        self.objs.clear()
        self.gt_objs.clear()
        if self.gt_plate is not None:
            h, w = read(frames_dir / "00000.jpg").shape[:2]
            gt = self.gt_plate[self.first : self.first + frame_count].astype(np.uint8)
            self._gt = np.stack(
                [cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) for m in gt]
            ).astype(bool)

    def _frame(self, i: int) -> np.ndarray:
        assert self.frames_dir is not None
        return read(self.frames_dir / f"{i:05d}.jpg")

    def add_points(
        self, frame: int, obj: str, pts: list[tuple[float, float]], labels: list[int]
    ) -> MaskResult:
        pos = [p for p, lab in zip(pts, labels, strict=True) if lab == 1]
        if self._gt is not None:
            gt = self._gt[frame]
            hit = any(
                gt[int(y), int(x)]
                for x, y in pos
                if 0 <= int(y) < gt.shape[0] and 0 <= int(x) < gt.shape[1]
            )
            mask = gt.copy() if hit else np.zeros_like(gt)
            if hit:
                self.gt_objs.add(obj)
        else:
            img = self._frame(frame)
            mask = np.zeros(img.shape[:2], bool)
            for x, y in pos:
                ff = np.zeros((img.shape[0] + 2, img.shape[1] + 2), np.uint8)
                cv2.floodFill(
                    img.copy(),
                    ff,
                    (int(x), int(y)),
                    (0, 0, 0),
                    (12,) * 3,
                    (12,) * 3,
                    cv2.FLOODFILL_MASK_ONLY | 4,
                )
                mask |= ff[1:-1, 1:-1].astype(bool)
        for (x, y), lab in zip(pts, labels, strict=True):
            if lab == 0:
                cv2.circle(mask.view(np.uint8), (int(x), int(y)), 6, 0, -1)
        self.objs[obj] = mask
        return MaskResult(obj, mask, None, 1.0)

    def add_box(self, frame: int, obj: str, box: tuple[float, float, float, float]) -> MaskResult:
        x0, y0, x1, y1 = (round(v) for v in box)
        if self._gt is not None:
            mask = np.zeros_like(self._gt[frame])
            mask[y0:y1, x0:x1] = self._gt[frame][y0:y1, x0:x1]
            if mask.any():
                self.gt_objs.add(obj)
        else:
            img = self._frame(frame)
            mask = np.zeros(img.shape[:2], bool)
            mask[y0:y1, x0:x1] = True
        self.objs[obj] = mask
        return MaskResult(obj, mask, None, 1.0)

    def add_concept(self, frame: int, text: str, score_threshold: float) -> list[MaskResult]:
        if self._gt is None:
            return []
        n, labels = cv2.connectedComponents(self._gt[frame].astype(np.uint8))
        out = []
        for k in range(1, n):
            key = f"_concept_{k}"
            m = labels == k
            self.objs[key] = m
            self.gt_objs.add(key)
            out.append(MaskResult(key, m, None, 0.9))
        return out

    def rename_object(self, old: str, new: str) -> None:
        self.objs[new] = self.objs.pop(old)
        if old in self.gt_objs:
            self.gt_objs.discard(old)
            self.gt_objs.add(new)

    def add_mask(self, frame: int, obj: str, mask: np.ndarray) -> None:
        self.objs[obj] = mask.astype(bool)
        if self._gt is not None and mask.any():
            self.gt_objs.add(obj)

    def propagate(
        self, start: int, end: int, direction: Direction, objs: list[str] | None
    ) -> Iterator[FrameMasks]:
        step = 1 if direction == "fwd" else -1
        targets = [o for o in self.objs if objs is None or o in objs]
        for i in range(start, end + step, step):
            if self.delay:
                time.sleep(self.delay)
            results = []
            for o in targets:
                if o in self.gt_objs and self._gt is not None:
                    m = self._gt[i].copy()
                else:
                    m = self.objs[o]
                self.objs[o] = m
                results.append(MaskResult(o, m, None, 1.0))
            yield FrameMasks(i, results)

    def remove_object(self, obj: str) -> None:
        self.objs.pop(obj, None)
        self.gt_objs.discard(obj)

    def close(self) -> None:
        self.objs.clear()
        self.frames_dir = None
