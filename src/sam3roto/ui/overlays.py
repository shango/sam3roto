"""Mask overlays (PRD 11): each visible object filled at 35% and outlined, read off the UI
thread from `masks.sqlite` (read-only: the engine is its only writer).

Masks are stored at model-frame size; the fill is an RGBA image stretched over the plate
like the model view, and outlines are polygons in plate pixels, drawn with a cosmetic 1 px
pen so they stay one screen pixel wide at any zoom.
"""

import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import QObject, Signal

from sam3roto.store.masks import MaskStore

FILL_ALPHA = round(0.35 * 255)
KEEP = 64  # overlays cached (frames)


def hex_rgb(color: str) -> tuple[int, int, int]:
    c = color.lstrip("#")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


@dataclass
class Overlay:
    frame: int
    fill: np.ndarray | None  # (h, w, 4) RGBA at mask size, or None when nothing shows
    outlines: list[tuple[str, list[np.ndarray]]] = field(default_factory=list)  # colour, polys


def build_overlay(
    frame: int,
    masks: dict[str, np.ndarray],
    styles: Sequence[tuple[str, str]],
    plate_size: tuple[int, int],
) -> Overlay:
    """Overlay of `masks` for `styles` = [(obj, colour)] from back to front (the front object
    is drawn last, so it wins where objects overlap). Outline points are plate pixels."""
    drawn = [(o, c) for o, c in styles if o in masks]
    if not drawn:
        return Overlay(frame, None)
    h, w = masks[drawn[0][0]].shape
    sx, sy = plate_size[0] / w, plate_size[1] / h
    fill = np.zeros((h, w, 4), np.uint8)
    outlines: list[tuple[str, list[np.ndarray]]] = []
    for obj, color in drawn:
        m = masks[obj]
        fill[m] = (*hex_rgb(color), FILL_ALPHA)
        contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        polys = []
        for c in contours:
            p = c.reshape(-1, 2).astype(np.float64)
            polys.append(np.c_[(p[:, 0] + 0.5) * sx - 0.5, (p[:, 1] + 0.5) * sy - 0.5])
        outlines.append((color, polys))
    return Overlay(frame, fill, outlines)


class MaskOverlays(QObject):
    """Builds overlays on one worker thread (its own read-only store connection) and keeps
    the last `KEEP` frames. `ready(frame)` follows `request`; `invalidate` drops frames whose
    masks changed (on `mask_ready`) or everything (when styles change)."""

    ready = Signal(int)
    states_ready = Signal(object)  # MaskStore.frame_states(), for the timeline

    def __init__(self, store_path: Path, plate_size: tuple[int, int], parent=None) -> None:
        super().__init__(parent)
        self.store_path = store_path
        self.plate_size = plate_size
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="mask-read")
        self._store: MaskStore | None = None  # used on the worker thread only
        self._lock = threading.Lock()
        self._cache: OrderedDict[tuple[int, tuple[tuple[str, str], ...]], Overlay] = OrderedDict()
        # A result is dropped if its frame's masks (or all styles) changed while it was built.
        self._epoch = 0
        self._frame_gen: dict[int, int] = {}
        self._closed = False  # after shutdown, requests (late timers, notifications) are dropped

    def _submit(self, fn: Callable[..., None], *args: Any) -> None:
        if not self._closed:
            self._pool.submit(fn, *args)

    def get(self, frame: int, styles: Sequence[tuple[str, str]]) -> Overlay | None:
        """The overlay now if cached, else None and `ready(frame)` once it is built."""
        key = (frame, tuple(styles))
        with self._lock:
            ov = self._cache.get(key)
            if ov is not None:
                self._cache.move_to_end(key)
                return ov
            stamp = (self._epoch, self._frame_gen.get(frame, 0))
        self._submit(self._build, key, stamp)
        return None

    def invalidate(self, frames: Iterable[int] | None = None) -> None:
        with self._lock:
            if frames is None:
                self._epoch += 1
                self._cache.clear()
                return
            drop = set(frames)
            for f in drop:
                self._frame_gen[f] = self._frame_gen.get(f, 0) + 1
            for key in [k for k in self._cache if k[0] in drop]:
                del self._cache[key]

    def request_states(self) -> None:
        """Current frame states of every object, read on the worker; `states_ready` follows."""
        self._submit(self._states)

    def _states(self) -> None:
        if self._store is None:
            self._store = MaskStore.reader(self.store_path)
        self.states_ready.emit({} if self._store is None else self._store.frame_states())

    def _build(self, key: tuple[int, tuple[tuple[str, str], ...]], stamp: tuple[int, int]) -> None:
        frame, styles = key
        if self._store is None:
            self._store = MaskStore.reader(self.store_path)
        masks = (
            {} if self._store is None else self._store.frame_masks(frame, [o for o, _ in styles])
        )
        ov = build_overlay(frame, masks, styles, self.plate_size)
        with self._lock:
            if stamp != (self._epoch, self._frame_gen.get(frame, 0)):
                return  # masks or styles changed meanwhile; the UI asks again
            self._cache[key] = ov
            while len(self._cache) > KEEP:
                self._cache.popitem(last=False)
        self.ready.emit(frame)

    def shutdown(self) -> None:
        def close() -> None:
            if self._store is not None:
                self._store.close()

        if self._closed:
            return
        self._closed = True
        self._pool.submit(close)
        self._pool.shutdown(wait=False)
