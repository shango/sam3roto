"""Deterministic stand-in for SAM 3.1 so the engine runs without a GPU.

With ground truth (`gt.npz` from tools/make_synthetic.py) a positive click inside the GT
object returns the GT mask and propagation returns GT masks. Without ground truth a click
flood-fills a similar-colour region and propagation carries the last mask forward.

Like SAM 3.1 (decision 0007) it groups objects into one propagation pass per concept text
plus one for clicked objects, and returns low-resolution logits (`LOGITS_SIZE` square).
"""

import json
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from sam3roto.engine.adapter import AdapterOOM, Direction, FrameMasks, MaskResult
from sam3roto.io.model_frames import read
from sam3roto.rpc.protocol import RpcError

LOGITS_SIZE = 64


def fake_logits(mask: np.ndarray) -> np.ndarray:
    """Square low-resolution logits whose upsampled zero contour follows `mask`."""
    size = (LOGITS_SIZE, LOGITS_SIZE)
    small = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    return (small - 0.5) * 16.0


class FakeSamAdapter:
    def __init__(
        self,
        gt: Path | None = None,
        delay: float = 0.0,
        oom_over: int | None = None,
        load_s: float = 0.0,
        load_error: str | None = None,
    ) -> None:
        # Test hooks for the UI (FR-APP-07): the model takes `load_s` seconds to load,
        # or never loads (`load_error`), as the real adapter reports in engine.status.
        self.created_at = time.monotonic()
        self.loaded_at = self.created_at + load_s
        self.load_error = load_error
        self.gt_plate = np.load(gt)["masks"] if gt else None  # (T, H, W) bool, plate res
        self.delay = delay
        self.oom_over = oom_over  # simulate OOM when a session has more frames than this
        self.frames_dir: Path | None = None
        self.first = 0  # shot index of session index 0
        self.count = 0
        self.objs: dict[str, np.ndarray] = {}  # last known mask per object
        self.gt_objs: set[str] = set()
        self.group: dict[str, str | None] = {}  # object -> concept text (None: clicked)
        self.passes_run: list[list[str]] = []  # test hook: objs of each propagate call
        self.opened: list[tuple[int, int]] = []  # test hook: (shot index, frames) per open
        self.restarts: list[tuple[int, str, int]] = []  # test hook: (shot index, obj,
        # neighbour count) per add_mask
        # Test hooks for decision 0012: the prompts held per object, {shot index: {"base",
        # "points", "labels", "box"}} as the real adapter records them, and (shot index,
        # obj, neighbour count) each time a correction started from a base mask.
        self.held: dict[str, dict[int, dict[str, Any]]] = {}
        self.bases: list[tuple[int, str, int]] = []
        self._gt: np.ndarray | None = None
        self.settings: dict[str, Any] = {}  # test hook: what engine.configure applied
        self.released = 0

    def info(self) -> dict[str, object]:
        out: dict[str, object] = {"model": "fake", "gpu": "none", "vram_used": 0}
        out["vram_total"] = 0
        now = time.monotonic()
        if self.load_error:
            out |= {"state": "error", "error": self.load_error}
        elif now < self.loaded_at:  # how long so far, as the real adapter reports it
            out |= {"state": "loading", "loading_s": now - self.created_at}
        else:
            out["load_s"] = self.loaded_at - self.created_at
        return out

    def _ready(self) -> None:
        """Like the real adapter: requests wait for the model, or get its load error."""
        if self.load_error:
            raise RpcError("E_NO_GPU", self.load_error)
        time.sleep(max(0.0, self.loaded_at - time.monotonic()))

    def capabilities(self) -> dict[str, Any]:
        return {
            "gpu": "fake",
            "compute_capability": "",
            "vram_total_gb": 0.0,
            "torch": "",
            "cuda": "",
            "kernels": [],
            "precisions": ["float32"],
            "compile_available": False,
        }

    def configure(self, settings: dict[str, Any]) -> None:
        self.settings.update(settings)

    def release(self) -> None:
        self.released += 1

    def open(self, frames_dir: Path, frame_count: int) -> None:
        self._ready()
        if self.oom_over is not None and frame_count > self.oom_over:
            raise AdapterOOM(f"simulated OOM for {frame_count} frames")
        self.frames_dir, self.count = frames_dir, frame_count
        # Window folders (see io.model_frames.window) record their first plate frame.
        meta = frames_dir / "frames.json"
        self.first = 0
        if meta.exists():
            win = json.loads(meta.read_text())
            shot_first = win.get("shot_first")
            if shot_first is None:  # a window folder from before shot_first
                shot_first = json.loads((frames_dir.parent / "meta.json").read_text())["first"]
            self.first = win["first"] - shot_first
        self.opened.append((self.first, frame_count))
        self.objs.clear()
        self.gt_objs.clear()
        self.group.clear()
        self.held.clear()
        if self.gt_plate is not None:
            h, w = read(frames_dir / "00000.jpg").shape[:2]
            gt = self.gt_plate[self.first : self.first + frame_count].astype(np.uint8)
            self._gt = np.stack(
                [cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) for m in gt]
            ).astype(bool)

    def _frame(self, i: int) -> np.ndarray:
        assert self.frames_dir is not None
        return read(self.frames_dir / f"{i:05d}.jpg")

    def _hold(self, frame: int, obj: str) -> dict[str, Any]:
        return self.held.setdefault(obj, {}).setdefault(
            self.first + frame, {"base": None, "points": [], "labels": [], "box": None}
        )

    def add_points(
        self,
        frame: int,
        obj: str,
        pts: list[tuple[float, float]],
        labels: list[int],
        base: np.ndarray | None = None,
        neighbours: Sequence[np.ndarray] = (),
    ) -> MaskResult:
        """Like SAM: a positive click inside the ground truth gives its mask. Otherwise the
        frame's base mask (decision 0012 item 3, kept from the first prompt on the frame)
        or nothing; negative clicks cut a small disc."""
        fresh = self.first + frame not in self.held.get(obj, {})
        held = self._hold(frame, obj)
        if fresh and base is not None and base.any():
            held["base"] = base.astype(bool)
            self.bases.append((self.first + frame, obj, len(neighbours)))
        held["points"], held["labels"] = list(pts), list(labels)
        pos = [p for p, lab in zip(pts, labels, strict=True) if lab == 1]
        start = held["base"]
        if self._gt is not None:
            gt = self._gt[frame]
            hit = any(
                gt[int(y), int(x)]
                for x, y in pos
                if 0 <= int(y) < gt.shape[0] and 0 <= int(x) < gt.shape[1]
            )
            if hit:
                mask = gt.copy()
            else:
                mask = np.zeros_like(gt) if start is None else start.copy()
            if hit or start is not None:
                self.gt_objs.add(obj)
        else:
            img = self._frame(frame)
            mask = np.zeros(img.shape[:2], bool) if start is None else start.copy()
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
        self.group[obj] = None
        return MaskResult(obj, mask, fake_logits(mask), 1.0, seeded=start is not None)

    def add_box(self, frame: int, obj: str, box: tuple[float, float, float, float]) -> MaskResult:
        self._hold(frame, obj)["box"] = tuple(box)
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
        self.group[obj] = None
        return MaskResult(obj, mask, fake_logits(mask), 1.0)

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
            self.group[key] = text
            out.append(MaskResult(key, m, fake_logits(m), 0.9))
        return out

    def rename_object(self, old: str, new: str) -> None:
        self.objs[new] = self.objs.pop(old)
        self.group[new] = self.group.pop(old, None)
        if old in self.held:
            self.held[new] = self.held.pop(old)
        if old in self.gt_objs:
            self.gt_objs.discard(old)
            self.gt_objs.add(new)

    def add_mask(
        self,
        frame: int,
        obj: str,
        mask: np.ndarray,
        concept: str | None = None,
        neighbours: Sequence[np.ndarray] = (),
    ) -> None:
        self.restarts.append((self.first + frame, obj, len(neighbours)))
        self.objs[obj] = mask.astype(bool)
        self.group[obj] = concept
        if self._gt is not None and mask.any():
            self.gt_objs.add(obj)

    def passes(self, objs: list[str]) -> list[list[str]]:
        texts = list(dict.fromkeys(t for o in objs if (t := self.group.get(o)) is not None))
        out = [[o for o in objs if self.group.get(o) == t] for t in texts]
        out.append([o for o in objs if o in self.objs and self.group.get(o) is None])
        return [g for g in out if g]

    def propagate(
        self, start: int, end: int, direction: Direction, objs: list[str] | None
    ) -> Iterator[FrameMasks]:
        step = 1 if direction == "fwd" else -1
        targets = [o for o in self.objs if objs is None or o in objs]
        self.passes_run.append(targets)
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
                results.append(MaskResult(o, m, fake_logits(m), 1.0))
            yield FrameMasks(i, results)

    def remove_object(self, obj: str) -> None:
        self.objs.pop(obj, None)
        self.gt_objs.discard(obj)
        self.group.pop(obj, None)
        self.held.pop(obj, None)

    def close(self) -> None:
        self.objs.clear()
        self.frames_dir = None
